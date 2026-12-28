"""DFT data for cubic (3rd-order) force constants of the most stable polymorph
of each oxide, by compressive sensing (ALAMODE LMODEL = enet).

Per structure, in the (smaller) cubic supercell:
  1. reference SCF of the undisplaced supercell (forces subtracted everywhere)
  2. harmonic finite displacements (0.02 A, ALM patterns) -> harmonic FCs of
     this supercell, to be held fixed (FC2XML) in the cubic fit
  3. N random configurations: every atom displaced by RAND_MAG in a random
     direction -> cubic FCs by elastic-net/LASSO
Settings as the harmonic phonons (ENCUT 800, LREAL Auto, Gamma-only via
vasp_gam) except EDIFF 1e-8, since cubic fits are more noise-sensitive.

Jobs are claimed through claim files in the shared work directory, so any
number of processes on any nodes can work the same queue:
    python3 run_cubic.py N_WORKERS NAME [NAME ...]
(names in priority order; scheduling rules at "Scheduling (v2)" below).
Fitting is a separate step (fit_cubic.py).

NAME_lf: the same supercell, harmonic patterns and random displacements as NAME
(copied from its directory), recomputed with LREAL = .FALSE.: LREAL = Auto left
2-3 meV/A rms grid-dependent forces in these supercells (see QHA/run_qha.py).

NAME_lfk: k-point check of the Gamma-only NAME_lf data: LREAL = .FALSE. with the "half"
k-mesh of the kconv study (vasp_std, KPAR 4) on a subset of NAME's configurations (the
reference, KCHECK_HARM harmonic patterns, the first KCHECK_RAND random ones). The Gamma
counterparts are the same tags of NAME_lf, run first through NAME_lf's own queue.
"""
import os
import sys
import time
import json
import shutil
import warnings
import traceback
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from ase.io import read

ROOT = Path("/home/rdettori/Projects/ET_Coatings")
sys.path.insert(0, str(ROOT / "Phonon_PBEsol_kconv"))
sys.path.insert(0, str(ROOT / "Alamode_convergence"))
warnings.filterwarnings("ignore")
import run_kconv as K
from alamode_lib import (species_order, write_alm_in, run_alm, parse_patterns_norder,
                         build_displaced_atoms, write_dfset)
from cached_vasp_calc import CachedVasp

HERE = Path(__file__).parent
K.VASP_CMD = K.VASP_CMD.replace("vasp_std", "vasp_gam")
HARM_MAG = 0.02
RAND_MAG = 0.04
SEED = 20261023
OVERDETERMINATION = 2.5      # random-config equations / free cubic parameters
MIN_RANDOM = 30

# name: (relaxed dir, functional, cubic supercell, cubic cutoff in A)
STRUCTURES = {
    "SiO2_quartz":   (ROOT / "PBE_D3/relax/SiO2_quartz",     "PBE+D3", (3, 3, 3), 6.0),
    "GeO2_P42mnm":   (ROOT / "VASP/ISIF3_PBEsol/GeO2/P42mnm", "PBEsol", (3, 3, 4), 5.5),
    "TiO2_I41amd":   (ROOT / "VASP/ISIF3_PBEsol/TiO2/I41amd", "PBEsol", (3, 3, 2), 5.5),
    "Ta2O5_C2c":     (ROOT / "VASP/ISIF3_PBEsol/Ta2O5/C2c",   "PBEsol", (1, 3, 3), 5.0),   # 6 A: 43k free cubic FCs
}
for _n in list(STRUCTURES):
    STRUCTURES[_n + "_lf"] = STRUCTURES[_n]
# k-check subsets: harmonic patterns (None: all, n: n evenly spaced) + first KCHECK_RAND random.
# Quartz is not checked: its Gamma-only LREAL = .FALSE. reference force is 0.21 meV/A (0.19 with
# the relaxation's full mesh), i.e. Gamma-only is converged for its 3x3x3 supercell.
KCHECK_HARM = {"TiO2_I41amd": None, "GeO2_P42mnm": None, "Ta2O5_C2c": 4}
KCHECK_RAND = 3
for _n in KCHECK_HARM:
    STRUCTURES[_n + "_lfk"] = STRUCTURES[_n]
SYMPREC = 1e-3


def incar(functional):
    t = K.INCAR_TEMPLATE.format(kpar=1).replace("EDIFF  =  1E-07", "EDIFF  =  1E-08")
    if functional == "PBE+D3":
        t = t.replace("GGA    =  PS", "IVDW   =  12")
    assert "EDIFF  =  1E-08" in t and ("IVDW" in t) == (functional == "PBE+D3")
    return t


def claim(path):
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, f"{os.uname().nodename} {os.getpid()} {time.strftime('%F %T')}\n".encode())
        os.close(fd)
        return True
    except FileExistsError:
        return False


def half_width(atoms):
    c = atoms.cell[:]
    return min(atoms.get_volume() / np.linalg.norm(np.cross(c[(i + 1) % 3], c[(i + 2) % 3]))
               for i in range(3)) / 2


def setup(name):
    """Supercell, inputs, pattern suggestion and the random configurations.
    Done once (claimed); other processes wait for setup.json."""
    if name.endswith(("_lf", "_lfk")):
        return setup_lf(name)
    struct_dir, functional, sc, cut = STRUCTURES[name]
    w = HERE / name
    w.mkdir(exist_ok=True)
    if not claim(w / "setup.lock"):
        while not (w / "setup.json").exists():
            time.sleep(30)
        return json.loads((w / "setup.json").read_text())
    _, _, conv = K.conventional_cell_and_path(read(struct_dir / "CONTCAR"), SYMPREC)
    kd = species_order(conv)
    s = conv.repeat(sc)
    assert half_width(s) >= cut - 1e-6, f"{name}: cutoff {cut} > half width {half_width(s):.2f}"
    s.write(w / "supercell.vasp", format="vasp", direct=True, sort=False)
    conv.write(w / "conventional.vasp", format="vasp", direct=True, sort=False)
    (w / "INCAR").write_text(incar(functional))
    (w / "POTCAR").write_bytes((struct_dir / "POTCAR").read_bytes())
    # harmonic patterns (fixed FC2 later) and free-parameter count of the cubic model
    write_alm_in(w / "alm_suggest_harm.in", name, "suggest", s, kd, norder=1)
    run_alm(w / "alm_suggest_harm.in", w / "alm_suggest_harm.log")
    patterns = parse_patterns_norder(w, name, norder=1)
    sw = w / "count_cubic"; sw.mkdir(exist_ok=True)
    write_alm_in(sw / "alm.in", name, "suggest", s, kd, norder=2, cubic_cutoff_ang=cut)
    run_alm(sw / "alm.in", sw / "alm.log")
    n_cubic = int([l for l in (sw / "alm.log").read_text().splitlines() if "free  ANHARM3" in l][0].split()[-1])
    n_random = max(MIN_RANDOM, int(np.ceil(OVERDETERMINATION * n_cubic / (3 * len(s)))))
    rng = np.random.default_rng(SEED)
    u = rng.normal(size=(n_random, len(s), 3))
    u *= RAND_MAG / np.linalg.norm(u, axis=2, keepdims=True)
    np.save(w / "random_disp.npy", u)
    info = dict(name=name, functional=functional, supercell=sc, cubic_cutoff=cut, nat=len(s), kd=kd,
                n_harm=len(patterns), n_cubic_free=n_cubic, n_random=n_random,
                half_width=round(half_width(s), 3), rand_mag=RAND_MAG, harm_mag=HARM_MAG)
    (w / "setup.json").write_text(json.dumps(info, indent=1))
    K.log(f"{name}: setup done: {info}")
    return info


def setup_lf(name):
    """Copy the configurations of NAME (supercell, patterns, random displacements, POTCAR)
    and its INCAR with LREAL = .FALSE. as the only change (_lfk: also KPAR 4 and a KPOINTS
    file with the half k-mesh, and the subset of configurations to run)."""
    base_name, variant = name.rsplit("_", 1)
    base, w = HERE / base_name, HERE / name
    w.mkdir(exist_ok=True)
    if claim(w / "setup.lock"):
        for f in ("supercell.vasp", "conventional.vasp", "random_disp.npy", "POTCAR"):
            shutil.copy(base / f, w / f)
        shutil.copy(base / f"{base.name}.pattern_HARMONIC", w / f"{name}.pattern_HARMONIC")
        t = (base / "INCAR").read_text().replace("LREAL  =  Auto", "LREAL  = .FALSE.")
        assert "LREAL  = .FALSE." in t
        info = json.loads((base / "setup.json").read_text())
        info.update(name=name, copied_from=str(base))
        if variant == "lfk":
            t = t.replace("KPAR   =  1", "KPAR   =  4")
            assert "KPAR   =  4" in t
            mesh = K.supercell_mesh(read(base / "supercell.vasp"), "half")
            # KPOINTS before setup.json: other processes start as soon as setup.json exists
            (w / "KPOINTS").write_text(f"Gamma-centered, half kconv mesh\n0\nGamma\n{mesh[0]} {mesh[1]} {mesh[2]}\n0 0 0\n")
            nh = KCHECK_HARM[base_name]
            harm = range(info["n_harm"]) if nh is None else np.unique(np.linspace(0, info["n_harm"] - 1, nh).round().astype(int))
            info.update(kmesh=list(mesh), kcheck_tags=[f"harm_{i:03d}" for i in harm] +
                        [f"rand_{i:03d}" for i in range(KCHECK_RAND)])
        (w / "INCAR").write_text(t)
        (w / "setup.json").write_text(json.dumps(info, indent=1))
        K.log(f"{name}: setup copied from {base.name} (LREAL = .FALSE."
              f"{', k-mesh ' + str(info['kmesh']) + ', ' + str(len(info['kcheck_tags'])) + ' configs' if variant == 'lfk' else ''})")
    while not (w / "setup.json").exists():
        time.sleep(30)
    return json.loads((w / "setup.json").read_text())


def calculator(w, ncores):
    if (w / "KPOINTS").exists():      # NAME_lfk: k-mesh, vasp_std
        return CachedVasp(incar_path=w / "INCAR", potcar_path=w / "POTCAR",
                          kpoints_lines=(w / "KPOINTS").read_text(),
                          vasp_cmd=K.VASP_CMD.replace("vasp_gam", "vasp_std"), work_root=w / "vasp_runs", ncores=ncores)
    return CachedVasp(incar_path=w / "INCAR", potcar_path=w / "POTCAR",
                      kpoints_lines="Gamma-only\n0\nGamma\n1 1 1\n0 0 0\n",
                      vasp_cmd=K.VASP_CMD, work_root=w / "vasp_runs", ncores=ncores)


def job_list(name, info, s):
    w = HERE / name
    patterns = parse_patterns_norder(w, name, norder=1)
    jobs = [(f"harm_{i:03d}", *build_displaced_atoms(s, p, HARM_MAG)) for i, p in enumerate(patterns)]
    u = np.load(w / "random_disp.npy")
    for i in range(info["n_random"]):
        a = s.copy(); a.positions = s.positions + u[i]
        jobs.append((f"rand_{i:03d}", a, u[i]))
    if "kcheck_tags" in info:
        jobs = [j for j in jobs if j[0] in info["kcheck_tags"]]
    return jobs


# ---------------------------------------------------------------------------------------
# Scheduling (v2, 2026-11-06; v1 kept in run_cubic_v1.py). v1 computed a structure's
# reference SCF only after every job of the process had finished, and processes on other
# nodes waited idle for it: with 12-20 h k-mesh jobs that idled whole nodes for hours.
# v2 is one event loop per process over all queued structures:
#   - a reference SCF is claimed as soon as the whole node is free (Gamma ones first) and
#     runs on all N_WORKERS x NCORES_PER_JOB cores; while one is claimable nobody starts
#     new jobs on this node (reservation), so that happens within one job length;
#   - otherwise free slots take the first unclaimed job (queue order) whose structure's
#     reference is done; structures waiting for a reference elsewhere are skipped, not
#     waited for;
#   - free slots = N_WORKERS - own - other VASP jobs on the node (ranks / NCORES_PER_JOB),
#     so a v2 process can start beside a v1 process that is still finishing its jobs.
# Claims: <tag>.claim / ref.claim (O_EXCL). A <tag>.lock / ref.lock is a v1 claim and is
# respected, except "HOLD ..." locks (placed so that v1 processes leave the job to v2;
# v2 also writes one when it claims an item without lock). "DROPPED ..." locks are
# permanent: the job is deliberately not run.
POLL = 30
HOLD = "HOLD"


def _v1_lock(path):
    """True if path is a lock that v2 must respect (a v1 claim or DROPPED)."""
    try:
        return not path.read_text().startswith(HOLD)
    except FileNotFoundError:
        return False


def is_taken(d, stem):
    return (d / f"{stem}.claim").exists() or _v1_lock(d / f"{stem}.lock")


def try_claim(d, stem):
    if is_taken(d, stem) or not claim(d / f"{stem}.claim"):
        return False
    lock = d / f"{stem}.lock"
    if not lock.exists():
        try:      # keep v1 processes off it
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"{HOLD} (v2 claim {os.uname().nodename} {os.getpid()})\n".encode())
            os.close(fd)
        except FileExistsError:
            pass
    if _v1_lock(lock):            # a v1 process got there first
        (d / f"{stem}.claim").unlink(missing_ok=True)
        return False
    return True


def node_vasp_ranks():
    import subprocess
    out = subprocess.run(["ps", "-eo", "comm"], capture_output=True, text=True).stdout.split()
    return sum(c in ("vasp_std", "vasp_gam") for c in out)


def run_ref(name, s, ncores):
    w = HERE / name
    try:
        t0 = time.time()
        calc = calculator(w, K.NCORES_PER_JOB)
        calc.run_reference_scf(s, w / "reference_scf", ncores=ncores)
        f = calc.reference_forces(s, w / "reference_scf")
        np.save(w / "f_ref.tmp.npy", f)
        os.replace(w / "f_ref.tmp.npy", w / "f_ref.npy")
        K.log(f"{name}: reference SCF done ({time.time() - t0:.0f}s, {ncores} cores), "
              f"residual max {1000 * np.abs(f).max():.1f} meV/A")
        return True
    except Exception as e:
        K.log(f"{name}: reference FAILED ({e}); claim released")
        (w / "ref.claim").unlink(missing_ok=True)
        return False


def run_job(name, tag, atoms, disp):
    w = HERE / name
    out = w / "forces" / f"{tag}.npz"
    try:
        calc = calculator(w, K.NCORES_PER_JOB)
        calc.reference_chgcar = w / "reference_scf" / "CHGCAR"
        atoms.calc = calc
        tmp = w / "forces" / f"tmp_{tag}.npz"      # not matched by the fits' "rand_*.npz" globs
        np.savez(tmp, disp=disp, force=atoms.get_forces())
        os.replace(tmp, out)
        return True
    except Exception as e:
        K.log(f"{name} {tag}: FAILED ({e}); claim released for retry")
        (w / "forces" / f"{tag}.claim").unlink(missing_ok=True)
        return False


class Entry:
    """One queued structure (only: subset of its tags, for the Gamma half of a k-check)."""
    def __init__(self, name, only=None):
        self.name, self.info = name, setup(name)
        self.w = HERE / name
        (self.w / "forces").mkdir(exist_ok=True)
        self.s = read(self.w / "supercell.vasp")
        self.jobs = [j for j in job_list(name, self.info, self.s) if only is None or j[0] in only]
        self.kmesh = (self.w / "KPOINTS").exists()

    def ref_done(self):
        return (self.w / "f_ref.npy").exists()

    def open_jobs(self, fails):
        d = self.w / "forces"
        return [j for j in self.jobs if not (d / f"{j[0]}.npz").exists()
                and fails.get((self.name, j[0]), 0) < 2 and not is_taken(d, j[0])]


def main():
    K.N_WORKERS = int(sys.argv[1])
    names = sys.argv[2:]
    K.PROGRESS_FILE = HERE / "progress.txt"
    N, C = K.N_WORKERS, K.NCORES_PER_JOB
    tag_run = f"{os.uname().nodename} pid {os.getpid()}"
    K.log(f"=== cubic data v2 [{tag_run}]: {names}, {N}x{C} cores ===")
    entries = []
    for name in names:
        if name.endswith("_lfk"):       # Gamma counterparts first, through NAME_lf
            entries.append(Entry(name[:-1], only=set(setup(name)["kcheck_tags"])))
        entries.append(Entry(name))
    t0, running, fails, ok, n_sub = time.time(), [], {}, 0, 0
    with ThreadPoolExecutor(max_workers=N) as ex:
        while True:
          try:
            still = []
            for f, k, key in running:
                if not f.done():
                    still.append((f, k, key))
                elif f.result():
                    ok += key[1] != "ref"
                else:
                    fails[key] = fails.get(key, 0) + 1
            running = still
            own = sum(k for _, k, _ in running)
            foreign = max(0, -(-(node_vasp_ranks() - own * C) // C))
            free = N - own - foreign
            # reference SCFs (Gamma first), whole node each
            refs = [e for e in sorted(entries, key=lambda e: e.kmesh)
                    if not e.ref_done() and fails.get((e.name, "ref"), 0) < 2 and e.open_jobs(fails)
                    and not is_taken(e.w, "ref")]
            if refs:
                if free >= N and try_claim(refs[0].w, "ref"):
                    e = refs[0]
                    K.log(f"{e.name}: reference SCF claimed [{tag_run}], {N * C} cores")
                    running.append((ex.submit(run_ref, e.name, e.s, N * C), N, (e.name, "ref")))
                time.sleep(POLL)
                continue
            waiting = any(not e.ref_done() and e.open_jobs(fails) for e in entries)
            for e in entries:
                if free <= 0 or not e.ref_done():
                    continue
                for tag, atoms, disp in e.open_jobs(fails):
                    if free <= 0:
                        break
                    if not try_claim(e.w / "forces", tag):
                        continue
                    K.wait_for_memory(own + foreign)
                    running.append((ex.submit(run_job, e.name, tag, atoms, disp), 1, (e.name, tag)))
                    free -= 1; own += 1; n_sub += 1
            if not running and not waiting and not any(e.ref_done() and e.open_jobs(fails) for e in entries):
                break
            time.sleep(POLL)
          except Exception as exc:        # e.g. a transient file-system error: keep the jobs going
            K.log(f"[{tag_run}] scheduler pass error: {exc!r}")
            traceback.print_exc()
            time.sleep(POLL)
    for e in entries:
        n_done = sum((e.w / "forces" / f"{t}.npz").exists() for t, _, _ in e.jobs)
        K.log(f"{e.name}: {n_done}/{len(e.jobs)} queued configurations done overall")
    K.log(f"=== [{tag_run}] finished: ran {ok}/{n_sub} jobs (+ references) in {time.time() - t0:.0f}s ===")


if __name__ == "__main__":
    main()
