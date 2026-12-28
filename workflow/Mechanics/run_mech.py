"""Mechanical properties (user approved Nov 17: items A and B; item G is analysis only).

A  GeO2 static E(V) over V/V0 = 0.92 ... 1.08 (step 0.02) with the QHA relax_tight protocol (ISIF = 4,
   symmetrised start, Gamma-centred k-mesh, restarted until max|F| < 0.5 meV/A and deviatoric stress
   < 0.03 kB), i.e. the protocol of the existing QHA E0(V) points (0.99 ... 1.03), on a wider range.
B  Relaxed-ion elastic tensors of the four production structures by stress-strain: each of the 6 Voigt
   strains at -1, -0.5, +0.5, +1 % plus the unstrained reference; cell fixed, ions relaxed (ISIF = 2) and
   restarted until max|F| < 0.5 meV/A. Same INCAR as the equilibrium relaxation (quartz PBE+D3(BJ), others
   PBEsol, ENCUT 800, EDIFF 1e-8, LREAL .FALSE.) and the same k-mesh density, Gamma-centred (the even
   Monkhorst-Pack meshes are not hexagonal-symmetric, see QHA/run_qha.py relax_tight). GeO2 also with
   VASP IBRION = 6 (finite strains + internal relaxation from the Hessian) as a method cross-check.

Jobs are directories with job.json, claimed through job.claim (any number of processes on any node):
    python3 run_mech.py setup
    python3 run_mech.py run N_WORKERS [GATE ...]
GATE: "claimed" = start only once all anatase +/-u pair runs are claimed (anatase keeps priority);
      "log:TEXT" = start only once TEXT appears in Anharmonic/progress.txt (e.g. the end of the anatase
      analysis chain on that node). A job starts only if 16 physical cores and 40 GB are free.
"""
import os
import re
import sys
import json
import time
import socket
import subprocess
import traceback
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from ase.io import read, write
from ase.spacegroup.symmetrize import refine_symmetry

ROOT = Path("/home/rdettori/Projects/ET_Coatings")
HERE = Path(__file__).parent
sys.path.insert(0, str(ROOT / "QHA"))
import run_qha as Q          # relax_tight, run_vasp, deviatoric_kB (and run_kconv as Q.K)

NCORES = 16
PROGRESS = HERE / "progress.txt"
Q.K.PROGRESS_FILE = PROGRESS
RELAX = {  # production equilibrium relaxations (the structures of the phonon/kappa supercells)
    "SiO2_quartz": ROOT / "PBE_D3/relax/SiO2_quartz",
    "GeO2_P42mnm": ROOT / "VASP/ISIF3_PBEsol/GeO2/P42mnm",
    "TiO2_I41amd": ROOT / "VASP/ISIF3_PBEsol/TiO2/I41amd",
    "Ta2O5_C2c":   ROOT / "VASP/ISIF3_PBEsol/Ta2O5/C2c",
}
# Dec 1 (user request): PBE elastic tensors of the three PBEsol oxides (PBE leg of the uMLIP comparison), same
# protocol at the PBE equilibrium of PBE_ref/relax_pbe.py; jobs under elastic/<name>_pbe, written by setup_pbe,
# each waiting for the PBE relaxation (needs -> its DONE marker).
for _n, _s in (("GeO2_P42mnm", "GeO2/P42mnm"), ("TiO2_I41amd", "TiO2/I41amd"), ("Ta2O5_C2c", "Ta2O5/C2c")):
    RELAX[_n + "_pbe"] = ROOT / "VASP/ISIF3_PBE" / _s
ORDER = ["GeO2_P42mnm", "TiO2_I41amd", "SiO2_quartz", "Ta2O5_C2c"]   # cheapest first
DELTAS = (-0.01, -0.005, 0.005, 0.01)
EOS_S = [round(0.92 + 0.02 * i, 3) for i in range(9)]
F_TOL_MEV = 0.5
ANATASE = ROOT / "Anharmonic/TiO2_I41amd_lfk/forces"


def log(msg):
    with open(PROGRESS, "a") as fh:
        fh.write(f"[{time.strftime('%F %T')}] {socket.gethostname()}: {msg}\n")


def voigt_strain(j, delta):
    """symmetric strain tensor for Voigt component j (0..5) with engineering value delta"""
    e = np.zeros(6); e[j] = delta
    return np.array([[e[0], e[5] / 2, e[4] / 2], [e[5] / 2, e[1], e[3] / 2], [e[4] / 2, e[3] / 2, e[2]]])


def set_keys(incar, pairs):
    for key, val in pairs:
        incar, n = re.subn(rf"(?m)^{key}\s*=.*$", f"{key:6s} =  {val}", incar)
        if n == 0:
            incar = incar.rstrip("\n") + f"\n{key:6s} =  {val}\n"
        assert n <= 1, key
    return incar


def gamma_kpoints(src):
    k = (src / "KPOINTS").read_text().splitlines()
    return "\n".join([k[0], "0", "Gamma", k[3], "0 0 0", ""])


def reference(name):
    a = read(RELAX[name] / "CONTCAR")
    refine_symmetry(a, symprec=1e-3)
    return a


def setup():
    jobs = []
    for s in EOS_S:
        jobs.append(dict(kind="eos", name="GeO2_P42mnm", s=s, dir=f"eos/GeO2_P42mnm/v{s:.3f}"))
    for name in ORDER:
        jobs.append(dict(kind="strain", name=name, j=None, delta=0.0, dir=f"elastic/{name}/ref"))
        for j in range(6):
            for dl in DELTAS:
                jobs.append(dict(kind="strain", name=name, j=j, delta=dl, dir=f"elastic/{name}/e{j + 1}_{dl:+.3f}"))
        if name == "GeO2_P42mnm":
            jobs.append(dict(kind="ibrion6", name=name, needs=f"elastic/{name}/ref", dir=f"elastic/{name}/ibrion6"))
    for prio, jb in enumerate(jobs):
        d = HERE / jb["dir"]; d.mkdir(parents=True, exist_ok=True)
        jb["prio"] = prio
        (d / "job.json").write_text(json.dumps(jb, indent=1))
    print(f"{len(jobs)} jobs written under {HERE}")


def setup_pbe():
    jobs = []
    for name in ("GeO2_P42mnm_pbe", "TiO2_I41amd_pbe", "Ta2O5_C2c_pbe"):
        needs = os.path.relpath(RELAX[name], HERE)
        jobs.append(dict(kind="strain", name=name, j=None, delta=0.0, needs=needs, dir=f"elastic/{name}/ref"))
        for j in range(6):
            for dl in DELTAS:
                jobs.append(dict(kind="strain", name=name, j=j, delta=dl, needs=needs, dir=f"elastic/{name}/e{j + 1}_{dl:+.3f}"))
    for prio, jb in enumerate(jobs):
        d = HERE / jb["dir"]; d.mkdir(parents=True, exist_ok=True)
        jb["prio"] = 1000 + prio
        (d / "job.json").write_text(json.dumps(jb, indent=1))
    print(f"{len(jobs)} PBE jobs written under {HERE}/elastic")


def stress_kB(d):
    """last 'in kB' line of OUTCAR: XX YY ZZ XY YZ ZX (VASP sign: positive = compressive)"""
    return [float(x) for x in [l for l in (d / "OUTCAR").read_text().splitlines() if "in kB" in l][-1].split()[2:8]]


def relax_strained(jb, d):
    name, src = jb["name"], RELAX[jb["name"]]
    if not (d / "POSCAR").exists():
        a = reference(name)
        if jb["j"] is not None:
            a.set_cell(a.cell[:] @ (np.eye(3) + voigt_strain(jb["j"], jb["delta"])).T, scale_atoms=True)
        write(d / "POSCAR", a, format="vasp", direct=True, sort=False)
    (d / "POTCAR").write_bytes((src / "POTCAR").read_bytes())
    (d / "KPOINTS").write_text(gamma_kpoints(src))
    for i in range(6):
        ediffg = max(2e-4 * 0.5 ** i, 5e-5)
        keys = [("ISIF", "2"), ("IBRION", "2"), ("NSW", "200"), ("EDIFFG", f"-{ediffg:.1E}"),
                ("SYMPREC", "1E-05"), ("LWAVE", ".FALSE."), ("LCHARG", ".FALSE.")]
        if jb.get("isym") is not None:   # Nov 19: GeO2 +/-1% shear e4/e5 stalled under ISYM = 2 (ZBRENT, ions never moved)
            keys.append(("ISYM", str(jb["isym"])))
        (d / "INCAR").write_text(set_keys((src / "INCAR").read_text(), keys))
        try:
            Q.run_vasp(d, NCORES)
        except RuntimeError:
            if "ZBRENT: fatal error in bracketing" not in (d / "vasp.out").read_text():
                raise
        if i == 0 and not (d / "clamped.json").exists():
            # first ionic step of the first pass: affinely strained ions = clamped-ion stress
            first = [l for l in (d / "OUTCAR").read_text().splitlines() if "in kB" in l][0].split()[2:8]
            (d / "clamped.json").write_text(json.dumps(dict(stress_kB_vasp=[float(x) for x in first])))
        fmax = 1000 * np.abs(read(d / "OUTCAR", index=-1).get_forces()).max()
        with open(d / "passes.txt", "a") as fh:
            fh.write(f"pass {i + 1} (EDIFFG -{ediffg:.1E}): max|F| {fmax:.3f} meV/A\n")
        if fmax < F_TOL_MEV:
            break
        os.replace(d / "CONTCAR", d / "POSCAR")
    else:
        raise RuntimeError(f"{d}: max|F| {fmax:.2f} meV/A after 6 passes")
    e0 = float([l for l in (d / "OSZICAR").read_text().splitlines() if "F=" in l][-1].split("E0=")[1].split()[0])
    res = dict(jb, stress_kB_vasp=stress_kB(d), max_force_meV=fmax, E0_eV=e0, passes=i + 1,
               volume_A3=read(d / "CONTCAR").get_volume(),
               clamped_stress_kB_vasp=json.loads((d / "clamped.json").read_text())["stress_kB_vasp"])
    (d / "result.json").write_text(json.dumps(res, indent=1))


def ibrion6(jb, d):
    src = RELAX[jb["name"]]
    (d / "POSCAR").write_text((HERE / jb["needs"] / "CONTCAR").read_text())
    (d / "POTCAR").write_bytes((src / "POTCAR").read_bytes())
    (d / "KPOINTS").write_text(gamma_kpoints(src))
    (d / "INCAR").write_text(set_keys((src / "INCAR").read_text(), (
        ("ISIF", "3"), ("IBRION", "6"), ("NFREE", "4"), ("POTIM", "0.015"), ("NSW", "1"), ("ISYM", "0"),
        ("EDIFFG", "-1E-03"), ("LWAVE", ".FALSE."), ("LCHARG", ".FALSE."))))
    Q.run_vasp(d, NCORES)
    if "TOTAL ELASTIC MODULI" not in (d / "OUTCAR").read_text():
        raise RuntimeError(f"{d}: no elastic moduli in OUTCAR")


def do_job(d):
    jb = json.loads((d / "job.json").read_text())
    t0 = time.time()
    try:
        if jb["kind"] == "eos":
            Q.relax_tight("GeO2_P42mnm_tight", jb["s"], d, NCORES)      # writes relax.json and DONE itself
        elif jb["kind"] == "strain":
            relax_strained(jb, d)
        elif jb["kind"] == "ibrion6":
            ibrion6(jb, d)
        (d / "DONE").touch()
        log(f"{jb['dir']} done in {(time.time() - t0) / 3600:.2f} h")
        return True
    except Exception:
        (d / "FAILED").write_text(traceback.format_exc())
        log(f"{jb['dir']} FAILED: {traceback.format_exc().strip().splitlines()[-1]}")
        return False


def busy_cores():
    """MPI ranks of VASP/anphon plus the threads of alm on this node"""
    n = 0
    for exe in ("vasp_std", "vasp_gam", "anphon"):
        r = subprocess.run(["pgrep", "-c", "-x", exe], capture_output=True, text=True)
        n += int(r.stdout.strip() or 0)
    r = subprocess.run(["ps", "-C", "alm", "-o", "nlwp="], capture_output=True, text=True)
    n += sum(int(x) for x in r.stdout.split())
    return n


def gates_open(gates):
    for g in gates:
        if g == "claimed":
            if len(list(ANATASE.glob("rand_0[3-8]?.claim"))) < 60:
                return False
        elif g.startswith("log:"):
            if g[4:] not in (ROOT / "Anharmonic/progress.txt").read_text():
                return False
        else:
            raise ValueError(g)
    return True


def unclaimed():
    """job dirs neither done nor claimed (by any process), in priority order"""
    out = []
    for f in HERE.glob("*/*/*/job.json"):
        d = f.parent
        if not (d / "DONE").exists() and not (d / "job.claim").exists():
            out.append((json.loads(f.read_text())["prio"], d))
    return [d for _, d in sorted(out)]


def claimable():
    out = []
    for d in unclaimed():
        jb = json.loads((d / "job.json").read_text())
        if not jb.get("needs") or (HERE / jb["needs"] / "DONE").exists():
            out.append(d)
    return out


def run(n_workers, gates):
    phys = os.cpu_count() // 2
    log(f"=== run_mech start: {n_workers} workers x {NCORES} cores, gates {gates}, {phys} physical cores ===")
    running, last = [], 0.0
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        while True:
            running = [f for f in running if not f.done()]
            todo = claimable()
            if not running and not unclaimed():     # everything done or taken by other processes
                break
            if todo and len(running) < n_workers and time.time() - last > 90 and gates_open(gates) \
                    and busy_cores() + NCORES <= phys and Q.K.mem_available_gb() > 40:
                d = todo[0]
                try:
                    fd = os.open(d / "job.claim", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                    os.write(fd, f"{socket.gethostname()} {os.getpid()} {time.strftime('%F %T')}\n".encode())
                    os.close(fd)
                except FileExistsError:
                    continue
                running.append(ex.submit(do_job, d)); last = time.time()
                continue
            time.sleep(30)
    log("=== run_mech end: no claimable jobs left ===")


if __name__ == "__main__":
    if sys.argv[1] == "setup":
        setup()
    elif sys.argv[1] == "setup_pbe":
        setup_pbe()
    elif sys.argv[1] == "run":
        run(int(sys.argv[2]), sys.argv[3:])
