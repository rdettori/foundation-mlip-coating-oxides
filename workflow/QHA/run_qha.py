"""Quasi-harmonic (volume-only) data for the most stable polymorphs.

For every (structure, volume factor s) task:
  1. fixed-volume relaxation (ISIF = 4) starting from the equilibrium cell scaled
     isotropically to s*V0; same functional/settings as the equilibrium relaxation
  2. Born charges + eps_inf (LEPSILON) at that volume, same functional
  3. harmonic phonons (Gamma-only supercell, vasp_gam, reference-force subtracted)
  4. NAC dispersion (nac_all / nac_primitive), then NAC harmonic thermodynamics
     on a uniform q-mesh (anphon MODE = phonons, KPMODE = 2 -> PREFIX.thermo)
Tasks are claimed through lock files, so any number of processes on any nodes
can share the queue:   python3 run_qha.py N_WORKERS [pm]
(pm: +/- displacement, EDIFF 1e-8 phonon rerun for PM_STRUCTURES, into v*/phonon_pm)
"""
import os
import re
import sys
import json
import time
import shutil
import warnings
import traceback
import subprocess
from pathlib import Path

import numpy as np
from ase.io import read, write
from ase.spacegroup.symmetrize import refine_symmetry

ROOT = Path("/home/rdettori/Projects/ET_Coatings")
sys.path.insert(0, str(ROOT / "Phonon_PBEsol_kconv"))
sys.path.insert(0, str(ROOT / "Alamode_convergence"))
sys.path.insert(0, str(ROOT / "Born_PBEsol"))
warnings.filterwarnings("ignore")
import run_kconv as K
import nac_all
import nac_primitive
from alamode_lib import parse_bands_min_freq

HERE = Path(__file__).parent
MPIRUN = "/home/rdettori/anaconda3/envs/vasp/bin/mpirun"
VASP_STD = "/home/rdettori/Softwares/vasp.6.4.3/bin/vasp_std"
ANPHON = "/home/rdettori/Softwares/alamode/_build/anphon/anphon"
K.VASP_CMD = K.VASP_CMD.replace("vasp_std", "vasp_gam")
BASE_TEMPLATE = K.INCAR_TEMPLATE
SYMPREC = 1e-3
DOS_DENSITY = 40.0          # q-mesh n_i = ceil(D/|a_i|) for the thermodynamics
TEMPS = "TMIN = 0; TMAX = 1200; DT = 10"
# one q-mesh per structure for all volumes (ceil() of the lattice lengths flipped GeO2 9<->10)
FIXED_MESH = {"GeO2_P42mnm": (10, 10, 14), "SiO2_quartz": (9, 9, 8), "Ta2O5_C2c": (6, 6, 8), "TiO2_I41amd": (8, 8, 8),
              "SiO2_quartz_tight": (9, 9, 8), "Ta2O5_C2c_tight": (6, 6, 8), "TiO2_I41amd_tight": (8, 8, 8),
              "GeO2_P42mnm_tight": (10, 10, 14), "Ta2O5_C2c_pbe": (6, 6, 8), "TiO2_I41amd_pbe": (8, 8, 8),
              "GeO2_P42mnm_pbe": (10, 10, 14)}
# +/- displacement rerun (central differences, EDIFF 1e-8) for the noise-limited structures
PM_STRUCTURES = ("SiO2_quartz", "Ta2O5_C2c")

# name: (equilibrium relaxation dir, functional, phonon supercell, centered?, volume factors)
STRUCTURES = {
    "GeO2_P42mnm": (ROOT / "VASP/ISIF3_PBEsol/GeO2/P42mnm", "PBEsol", (3, 3, 4), False,
                    (0.99, 1.00, 1.01, 1.02, 1.03)),
    "SiO2_quartz": (ROOT / "PBE_D3/relax/SiO2_quartz", "PBE+D3", (3, 3, 3), False,
                    (0.99, 1.00, 1.01, 1.02, 1.03, 1.04)),
    "Ta2O5_C2c":   (ROOT / "VASP/ISIF3_PBEsol/Ta2O5/C2c", "PBEsol", (1, 3, 3), True,
                    (0.99, 1.00, 1.01, 1.02, 1.03)),
    "TiO2_I41amd": (ROOT / "VASP/ISIF3_PBEsol/TiO2/I41amd", "PBEsol", (4, 4, 2), True,
                    (0.99, 1.00, 1.01, 1.02, 1.03)),
    # redo with every volume relaxed by the same tight protocol (relax_tight) + EDIFF 1e-8 phonons:
    # partially re-relaxed sets (ensure_shape on single volumes) gave inconsistent F_vib(V)
    "SiO2_quartz_tight": (ROOT / "PBE_D3/relax/SiO2_quartz", "PBE+D3", (3, 3, 3), False,
                          (0.97, 0.98, 0.99, 1.00, 1.01, 1.02, 1.03, 1.04, 1.05)),
    "Ta2O5_C2c_tight":   (ROOT / "VASP/ISIF3_PBEsol/Ta2O5/C2c", "PBEsol", (1, 3, 3), True,
                          (0.99, 1.00, 1.01, 1.02, 1.03)),
    "TiO2_I41amd_tight": (ROOT / "VASP/ISIF3_PBEsol/TiO2/I41amd", "PBEsol", (4, 4, 2), True,
                          (0.99, 1.00, 1.01, 1.02, 1.03)),
    "GeO2_P42mnm_tight": (ROOT / "VASP/ISIF3_PBEsol/GeO2/P42mnm", "PBEsol", (3, 3, 4), False,
                          (0.99, 1.00, 1.01, 1.02, 1.03)),
    # Dec 2 (user approval): PBE QHA of the three PBEsol oxides, the TIGHT protocol at the PBE equilibrium
    # (PBE_ref/README.md); same supercells, volume factors, q-meshes, one-sided/LREAL settings as the _tight sets
    "Ta2O5_C2c_pbe":   (ROOT / "VASP/ISIF3_PBE/Ta2O5/C2c", "PBE", (1, 3, 3), True, (0.99, 1.00, 1.01, 1.02, 1.03)),
    "TiO2_I41amd_pbe": (ROOT / "VASP/ISIF3_PBE/TiO2/I41amd", "PBE", (4, 4, 2), True, (0.99, 1.00, 1.01, 1.02, 1.03)),
    "GeO2_P42mnm_pbe": (ROOT / "VASP/ISIF3_PBE/GeO2/P42mnm", "PBE", (3, 3, 4), False, (0.99, 1.00, 1.01, 1.02, 1.03)),
}
PBE_QHA = ("Ta2O5_C2c_pbe", "TiO2_I41amd_pbe", "GeO2_P42mnm_pbe")
TIGHT = ("SiO2_quartz_tight", "TiO2_I41amd_tight", "Ta2O5_C2c_tight", "GeO2_P42mnm_tight")
# ALM's suggested patterns already contain every -u not related to a +u by site symmetry
# (anatase: only O -z; GeO2: 2 of 5 explicit, the other 3 equivalent), so adding -u to each
# pattern would only duplicate symmetry-equivalent runs; these use ALM's set as is (still EDIFF 1e-8)
ONE_SIDED = ("TiO2_I41amd_tight", "GeO2_P42mnm_tight", "TiO2_I41amd_pbe", "GeO2_P42mnm_pbe")
# phonons of the TIGHT sets with LREAL = .FALSE. (as the relaxations), into v*/phonon_lf, marker DONE_lf:
# LREAL = Auto left 2-3 meV/A rms grid-dependent (egg-box) forces in the undisplaced supercells, and
# the matching force-constant noise made the soft modes (< 150 cm^-1) and F_vib(V) jitter by volume
LREAL_FALSE = TIGHT + PBE_QHA

BORN_INCAR = """Global Parameters
ISTART =  0
ISPIN  =  1
ICHARG =  2
LREAL  = .FALSE.
ENCUT  =  800
PREC   =  Accurate
LWAVE  = .FALSE.
LCHARG = .FALSE.
ADDGRID= .TRUE.
LASPH  = .TRUE.
{gga}
Electronic Relaxation
ISMEAR =  0
SIGMA  =  0.05
NELM   =  200
EDIFF  =  1E-08

Linear response (Born charges, epsilon_infinity)
LEPSILON = .TRUE.
IBRION = -1
NSW    =  0

Parallelization
NCORE  =  1
"""


def claim(path):
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, f"{os.uname().nodename} {os.getpid()} {time.strftime('%F %T')}\n".encode())
        os.close(fd)
        return True
    except FileExistsError:
        return False


def vasp_env():
    env = dict(os.environ)
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[v] = "1"
    env["LD_LIBRARY_PATH"] = "/usr/lib/x86_64-linux-gnu:" + env.get("LD_LIBRARY_PATH", "")
    return env


# Dec 2: QHA_SHARE=1 (nodes shared with run_cubic.py / run_mech.py): every VASP launch waits until the node has
# that many free physical cores (counted from the running vasp ranks, as run_cubic.py does), and the serial steps
# (relaxation, Born, reference SCF) use QHA_SERIAL_CORES (default one job slot) instead of N_WORKERS slots.
SHARE = os.environ.get("QHA_SHARE") == "1"


def node_cores():
    out = subprocess.run(["lscpu", "-p=CORE,SOCKET"], capture_output=True, text=True).stdout
    return len({l for l in out.splitlines() if l and not l.startswith("#")})


def wait_cores(n):
    if not SHARE:
        return
    import random
    total = node_cores()
    while True:
        out = subprocess.run(["ps", "-eo", "comm"], capture_output=True, text=True).stdout.split()
        if sum(c in ("vasp_std", "vasp_gam") for c in out) + n <= total:
            return
        time.sleep(30 + 30 * random.random())


def serial_cores():
    return int(os.environ.get("QHA_SERIAL_CORES", K.NCORES_PER_JOB)) if SHARE else K.NCORES_PER_JOB * K.N_WORKERS


def run_vasp(d, ncores, attempts=4):
    for _ in range(attempts):
        wait_cores(ncores)
        with open(d / "vasp.out", "w") as fh:
            r = subprocess.run(f"{MPIRUN} -n {ncores} {VASP_STD}", shell=True, cwd=d,
                               stdout=fh, stderr=subprocess.STDOUT, env=vasp_env())
        if r.returncode == 0:
            return
        if "Missing comma" not in (d / "vasp.out").read_text():
            raise RuntimeError(f"VASP failed in {d} (rc {r.returncode})")
    raise RuntimeError(f"VASP failed {attempts} times in {d}")


def relax_fixed_volume(name, s, d, ncores):
    if (d / "DONE").exists():
        return
    src = STRUCTURES[name][0]
    d.mkdir(parents=True, exist_ok=True)
    a = read(src / "CONTCAR")
    a.set_cell(a.cell[:] * s ** (1 / 3), scale_atoms=True)
    write(d / "POSCAR", a, format="vasp", direct=True, sort=False)
    incar = re.sub(r"(?m)^ISIF\s*=.*$", "ISIF   =  4", (src / "INCAR").read_text())
    incar = re.sub(r"(?m)^(LWAVE|LCHARG)\s*=.*$", lambda m: f"{m.group(1):7s}= .FALSE.", incar)
    assert "ISIF   =  4" in incar
    (d / "INCAR").write_text(incar)
    for f in ("KPOINTS", "POTCAR"):
        shutil.copy(src / f, d / f)
    for _ in range(3):
        run_vasp(d, ncores)
        if "reached required accuracy" in (d / "OUTCAR").read_text():
            break
        os.replace(d / "CONTCAR", d / "POSCAR")
    else:
        raise RuntimeError(f"{d}: not converged after 3 passes")
    out = read(d / "CONTCAR")
    e0 = float([l for l in (d / "OSZICAR").read_text().splitlines() if "F=" in l][-1].split("E0=")[1].split()[0])
    info = dict(E0_eV=e0, V_A3=out.get_volume(), cellpar=out.cell.cellpar().tolist(), nat=len(out),
                symbols=out.get_chemical_symbols(), s=s,
                pressure_kB=float(re.findall(r"external pressure =\s*(\S+)", (d / "OUTCAR").read_text())[-1]))
    (d / "relax.json").write_text(json.dumps(info, indent=1))
    (d / "DONE").touch()
    K.log(f"{name} s={s:.3f}: relaxed, V={info['V_A3']:.3f} A^3, E0={e0:.6f} eV, P={info['pressure_kB']:.1f} kB")


TIGHT_F_MEV = 0.5     # relax_tight: max residual force (meV/A)
TIGHT_DEV_KB = 0.03   # relax_tight: max residual deviatoric stress (kB)


def relax_tight(name, s, d, ncores, passes=8):
    """Fixed-volume relaxation converged in forces AND cell shape. For the soft quartz
    framework the ISIF=4 / EDIFFG=-1e-2 (forces-only) relaxations left c/a and Si-O-Si
    zig-zagging with volume (+/-1.5e-4, +/-0.03 deg), which showed up as +/-0.8 meV/f.u.
    jitter in F_vib(V). Here: start symmetrised (P3_121), Gamma-centred k-mesh (the even
    Monkhorst-Pack 8x8x7 of the equilibrium run is not hexagonal-symmetric and let the
    structures drift to P1), restarted until max|F| < TIGHT_F_MEV and the deviatoric stress
    < TIGHT_DEV_KB. EDIFFG (forces only) tightens every pass: once the forces meet it at the
    first ionic step VASP stops without moving the cell, so a residual stress would never
    relax. An existing CONTCAR (earlier, looser criteria) is resumed."""
    if (d / "DONE").exists():
        return
    src = STRUCTURES[name][0]
    d.mkdir(parents=True, exist_ok=True)
    if (d / "CONTCAR").exists() and (d / "CONTCAR").stat().st_size > 0:
        os.replace(d / "CONTCAR", d / "POSCAR")
        with open(d / "passes.txt", "a") as fh:
            fh.write(f"resumed from CONTCAR: target max|F| < {TIGHT_F_MEV} meV/A, deviatoric < {TIGHT_DEV_KB} kB\n")
    else:
        a = read(src / "CONTCAR")
        v0 = a.get_volume()
        refine_symmetry(a, symprec=1e-3)
        a.set_cell(a.cell[:] * (s * v0 / a.get_volume()) ** (1 / 3), scale_atoms=True)
        write(d / "POSCAR", a, format="vasp", direct=True, sort=False)
    shutil.copy(src / "POTCAR", d / "POTCAR")
    kpts = (src / "KPOINTS").read_text().splitlines()
    (d / "KPOINTS").write_text("\n".join([kpts[0], "0", "Gamma", kpts[3], "0 0 0", ""]))
    for i in range(passes):
        incar = (src / "INCAR").read_text()
        ediffg = max(2e-4 * 0.25 ** i, 2e-5)
        for key, val in (("ISIF", "4"), ("EDIFFG", f"-{ediffg:.1E}"), ("SYMPREC", "1E-05"), ("NSW", "200")):
            incar, n = re.subn(rf"(?m)^{key}\s*=.*$", f"{key:6s} =  {val}", incar)
            assert n == 1, key
        (d / "INCAR").write_text(incar)
        try:
            run_vasp(d, ncores)
        except RuntimeError:
            # CG line search at the precision floor (ZBRENT bracketing error): VASP's advice is
            # to continue from CONTCAR, which the next pass does
            if "ZBRENT: fatal error in bracketing" not in (d / "vasp.out").read_text():
                raise
        fmax = 1000 * np.abs(read(d / "OUTCAR", index=-1).get_forces()).max()
        dev = deviatoric_kB(d)
        with open(d / "passes.txt", "a") as fh:
            fh.write(f"pass {i + 1} (EDIFFG -{ediffg:.1E}): max|F| {fmax:.3f} meV/A, deviatoric {dev:.3f} kB\n")
        if fmax < TIGHT_F_MEV and dev < TIGHT_DEV_KB:
            break
        os.replace(d / "CONTCAR", d / "POSCAR")
    else:
        raise RuntimeError(f"{d}: not converged after {passes} passes")
    out = read(d / "CONTCAR")
    e0 = float([l for l in (d / "OSZICAR").read_text().splitlines() if "F=" in l][-1].split("E0=")[1].split()[0])
    info = dict(E0_eV=e0, V_A3=out.get_volume(), cellpar=out.cell.cellpar().tolist(), nat=len(out),
                symbols=out.get_chemical_symbols(), s=s, max_force_meV=fmax, deviatoric_kB=dev, passes=i + 1,
                pressure_kB=float(re.findall(r"external pressure =\s*(\S+)", (d / "OUTCAR").read_text())[-1]))
    (d / "relax.json").write_text(json.dumps(info, indent=1))
    (d / "DONE").touch()
    K.log(f"{name} s={s:.3f}: tight relax done in {i + 1} passes, V={info['V_A3']:.3f} A^3, E0={e0:.6f} eV, "
          f"P={info['pressure_kB']:.1f} kB, max|F| {fmax:.2f} meV/A, deviatoric {dev:.3f} kB")


def born(name, relax_dir, d, ncores):
    if (d / "DONE").exists():
        return
    d.mkdir(parents=True, exist_ok=True)
    _, _, conv = K.conventional_cell_and_path(read(relax_dir / "CONTCAR"), SYMPREC)
    potcar = (relax_dir / "POTCAR").read_text()
    species = [l.split()[1].split("_")[0] for l in potcar.splitlines() if l.strip().startswith("PAW_PBE")]
    order = sorted(range(len(conv)), key=lambda i: species.index(conv[i].symbol))
    write(d / "POSCAR", conv[order], format="vasp", direct=True, sort=False)
    gga = {"PBEsol": "GGA    =  PS\n", "PBE": "GGA    =  PE\n"}.get(STRUCTURES[name][1], "")
    (d / "INCAR").write_text(BORN_INCAR.format(gga=gga))
    (d / "POTCAR").write_text(potcar)
    b = np.linalg.norm(conv.cell.reciprocal() * 2 * np.pi, axis=1)
    mesh = [max(1, int(np.ceil(x / K.K_SPACING_2PI))) for x in b]
    (d / "KPOINTS").write_text(f"Gamma-centered, 0.03 1/A\n0\nGamma\n{mesh[0]} {mesh[1]} {mesh[2]}\n0 0 0\n")
    run_vasp(d, ncores)
    if "BORN EFFECTIVE CHARGES" not in (d / "OUTCAR").read_text():
        raise RuntimeError(f"{d}: no Born charges")
    (d / "DONE").touch()


def thermo(name, nac_dir):
    """NAC harmonic thermodynamics from the verified NAC band input (same cell, masses, Born)."""
    t = (nac_dir / "anphon_bands.in").read_text()
    lat = np.array([[float(x) for x in l.split()] for l in
                    re.search(r"&cell\s*\n\s*\S+\s*\n(.*?)\n/", t, re.S).group(1).strip().splitlines()])
    mesh = FIXED_MESH.get(name) or [max(1, int(np.ceil(DOS_DENSITY / np.linalg.norm(a)))) for a in lat]
    d = nac_dir.parent / "thermo"
    d.mkdir(exist_ok=True)
    shutil.copy(nac_dir / "BORNINFO", d / "BORNINFO")
    t = t.replace("MODE = phonons", f"MODE = phonons\n  {TEMPS}")
    t = re.sub(r"&kpoint\n.*?\n/", f"&kpoint\n  2\n  {mesh[0]} {mesh[1]} {mesh[2]}\n/", t, flags=re.S)
    (d / "anphon.in").write_text(t)
    with open(d / "anphon.log", "w") as fh:
        subprocess.run([ANPHON, "anphon.in"], cwd=d, stdout=fh, stderr=subprocess.STDOUT,
                       env={"OMP_NUM_THREADS": "8", "PATH": "/usr/bin:/bin"}, check=True)
    if not (d / f"{name}.thermo").exists():
        raise RuntimeError(f"{d}: no .thermo written")
    return mesh


STRESS_TOL_KB = 0.8   # max residual deviatoric stress after the fixed-volume relaxation
REFRESH = (("TiO2_I41amd", 1.00),)   # non-PM points to re-relax (if needed) and rerun one-sided


def deviatoric_kB(relax_dir):
    s = [float(x) for x in [l for l in (relax_dir / "OUTCAR").read_text().splitlines() if "in kB" in l][-1].split()[2:8]]
    return max(s[:3]) - min(s[:3]) + 2 * max(abs(x) for x in s[3:])


def ensure_shape(name, s, w, ncores):
    """ISIF=4 with EDIFFG < 0 stops on forces only, so a point that starts force-free (the
    s=1.000 points, started from the ISIF=3 equilibrium) can keep a residual deviatoric
    stress and an off-trend c/a. Re-relax such points with an energy criterion and redo the
    Born charges (they depend on the structure). Returns True if the structure changed."""
    r = w / "relax"
    dev = deviatoric_kB(r)
    if dev <= STRESS_TOL_KB:
        return False
    K.log(f"{name} s={s:.3f}: residual deviatoric stress {dev:.2f} kB > {STRESS_TOL_KB}: re-relaxing (EDIFFG=+1e-6)")
    shutil.copy(r / "CONTCAR", r / "POSCAR")
    incar = re.sub(r"(?m)^EDIFFG\s*=.*$", "EDIFFG =  1E-06", (r / "INCAR").read_text())
    (r / "INCAR").write_text(incar)
    for _ in range(3):
        run_vasp(r, ncores)
        if "reached required accuracy" in (r / "OUTCAR").read_text():
            break
        os.replace(r / "CONTCAR", r / "POSCAR")
    out = read(r / "CONTCAR")
    info = json.loads((r / "relax.json").read_text())
    info.update(E0_eV=float([l for l in (r / "OSZICAR").read_text().splitlines() if "F=" in l][-1].split("E0=")[1].split()[0]),
                V_A3=out.get_volume(), cellpar=out.cell.cellpar().tolist(),
                pressure_kB=float(re.findall(r"external pressure =\s*(\S+)", (r / "OUTCAR").read_text())[-1]),
                rerelaxed=True)
    (r / "relax.json").write_text(json.dumps(info, indent=1))
    K.log(f"{name} s={s:.3f}: re-relaxed, deviatoric stress now {deviatoric_kB(r):.2f} kB, cellpar {np.round(out.cell.cellpar()[:3], 4).tolist()}")
    shutil.rmtree(w / "born" / name, ignore_errors=True)
    born(name, r, w / "born" / name, ncores)
    return True


def phonons_pm(name, w, sc, functional):
    """As run_kconv.run_one (Gamma rung) but with +/- displacement pairs and EDIFF 1e-8:
    central differences cancel the cubic contamination of one-sided 0.02 A patterns, and
    the tighter SCF and the doubled data set reduce the force-constant noise that limited
    the volume derivative of F_vib for quartz and Ta2O5."""
    path_segments, kpoints, conv = K.conventional_cell_and_path(read(w / "relax" / "CONTCAR"), SYMPREC)
    kd = K.species_order(conv)
    supercell = conv.repeat(sc)
    wd = w / ("phonon_lf" if name in LREAL_FALSE else "phonon_pm") / name / "gamma_k111"
    wd.mkdir(parents=True, exist_ok=True)
    bands = wd / f"{name}.bands"
    if bands.exists():
        return wd
    t = {"PBEsol": BASE_TEMPLATE, "PBE": BASE_TEMPLATE.replace("GGA    =  PS", "GGA    =  PE")}.get(
        functional, BASE_TEMPLATE.replace("GGA    =  PS", "IVDW   =  12"))
    assert ("GGA    =  PE" in t) == (functional == "PBE") and ("IVDW" in t) == (functional == "PBE+D3")
    t = t.replace("EDIFF  =  1E-07", "EDIFF  =  1E-08")
    assert "EDIFF  =  1E-08" in t
    if name in LREAL_FALSE:
        t = t.replace("LREAL  =  Auto", "LREAL  = .FALSE.")
        assert "LREAL  = .FALSE." in t
    (wd / "INCAR").write_text(t.format(kpar=1))
    (wd / "POTCAR").write_bytes((w / "relax" / "POTCAR").read_bytes())
    kpts = "Gamma-only\n0\nGamma\n1 1 1\n0 0 0\n"
    K.write_alm_in(wd / "alm_suggest.in", name, "suggest", supercell, kd, norder=1)
    K.run_alm(wd / "alm_suggest.in", wd / "alm_suggest.log")
    patterns = K.parse_patterns_norder(wd, name, norder=1)
    from cached_vasp_calc import CachedVasp
    ref = CachedVasp(incar_path=wd / "INCAR", potcar_path=wd / "POTCAR", kpoints_lines=kpts,
                     vasp_cmd=K.VASP_CMD, work_root=wd / "vasp_runs", ncores=K.NCORES_PER_JOB)
    if not (wd / "reference_scf" / "CHGCAR").exists():
        wait_cores(serial_cores())
    chg = ref.run_reference_scf(supercell, wd / "reference_scf", ncores=serial_cores())
    f_ref = ref.reference_forces(supercell, wd / "reference_scf")
    jobs, seen = [], set()
    for p in patterns:
        for sign in ((1.0,) if name in ONE_SIDED else (1.0, -1.0)):
            a, d = K.build_displaced_atoms(supercell, p, sign * K.DISP_MAGNITUDE)
            # ALM already pairs most +u patterns with a -u one: keep each configuration once
            # (a duplicate runs concurrently in the same cache directory and corrupts its OUTCAR)
            key = (np.round(d, 6) + 0.0).tobytes()
            if key not in seen:
                seen.add(key)
                jobs.append((a, d))
    K.log(f"{name} {w.name} [+/-]: {len(patterns)} patterns -> {len(jobs)} distinct +/- configurations, "
          f"residual force max {1000 * np.abs(f_ref).max():.1f} meV/A")
    from concurrent.futures import ThreadPoolExecutor
    forces = [None] * len(jobs)
    with ThreadPoolExecutor(max_workers=K.N_WORKERS) as ex:
        futs = {}
        for i, (a, _) in enumerate(jobs):
            if (wd / "vasp_runs" / ref._key(a) / "forces.npy").exists():     # cached: no queue/memory wait
                forces[i] = K.compute_force(a, wd / "INCAR", wd / "POTCAR", kpts, wd / "vasp_runs", chg)
                continue
            running = sum(not f.done() for f in futs)
            while running >= K.N_WORKERS:
                time.sleep(30)
                running = sum(not f.done() for f in futs)
            K.wait_for_memory(running)
            if SHARE:
                wait_cores(K.NCORES_PER_JOB)
            futs[ex.submit(K.compute_force, a, wd / "INCAR", wd / "POTCAR", kpts, wd / "vasp_runs", chg)] = i
            if SHARE:
                time.sleep(45)          # let the job's ranks appear before the next core count
        for f, i in futs.items():
            forces[i] = f.result()
    K.write_dfset(wd / "DFSET", [d for _, d in jobs], [f - f_ref for f in forces])
    K.write_alm_in(wd / "alm_optimize.in", name, "optimize", supercell, kd, norder=1, cutoff_ang=None, dfset="DFSET")
    if not K.run_alm(wd / "alm_optimize.in", wd / "alm_optimize.log"):
        raise RuntimeError(f"{wd}: alm optimize failed")
    K.write_anphon_bands_in(wd / "anphon_bands.in", name, f"{name}.xml", conv, kd, path_segments, kpoints)
    K.run_anphon(wd / "anphon_bands.in", wd / "anphon_bands.log", wd)
    if not bands.exists():
        raise RuntimeError(f"{wd}: anphon failed")
    return wd


def task_pm(name, s):
    _, functional, sc, centered, _ = STRUCTURES[name]
    w = HERE / name / f"v{s:.3f}"
    assert (w / "relax" / "DONE").exists() and (w / "born" / name / "DONE").exists()
    if ensure_shape(name, s, w, K.NCORES_PER_JOB * K.N_WORKERS):
        shutil.rmtree(w / "phonon_pm", ignore_errors=True)
    if (name, s) in REFRESH:
        # one-sided rerun with the original protocol (consistent with the other volumes)
        shutil.rmtree(w / "phonon", ignore_errors=True)
        (w / "DONE").unlink(missing_ok=True)
        task(name, s)
        (w / "DONE_pm").touch()
        return
    nac_thermo_pm(name, s, w)
    (w / "DONE_pm").touch()


def task_tight(name, s):
    w = HERE / name / f"v{s:.3f}"
    ncores = serial_cores()
    while (w / "task_relax.lock").exists():     # a tight_relax driver is relaxing this volume
        time.sleep(60)
    relax_tight(name, s, w / "relax", ncores)
    born(name, w / "relax", w / "born" / name, ncores)
    nac_thermo_pm(name, s, w)
    (w / "DONE_lf").touch()


def nac_thermo_pm(name, s, w):
    _, functional, sc, centered, _ = STRUCTURES[name]
    fc_dir = phonons_pm(name, w, sc, functional)
    if centered:
        nac_primitive.BORN = w / "born"
        nac_primitive.CASES = {name: fc_dir}
        nac_primitive.main()
        nac_dir = fc_dir / "prim_NAC"
    else:
        nac_all.BORN = w / "born"
        nac_all.FC = {name: (fc_dir, f"QHA+/- s={s:.3f}")}
        nac_all.main()
        nac_dir = fc_dir / "nac"
    mesh = thermo(name, nac_dir)
    K.log(f"{name} s={s:.3f} [+/-]: DONE (NAC min freq {parse_bands_min_freq(nac_dir / f'{name}.bands'):.2f} cm^-1, "
          f"thermo q-mesh {mesh})")


def task(name, s):
    _, functional, sc, centered, _ = STRUCTURES[name]
    w = HERE / name / f"v{s:.3f}"
    ncores = K.NCORES_PER_JOB * K.N_WORKERS
    relax_fixed_volume(name, s, w / "relax", ncores)
    born(name, w / "relax", w / "born" / name, ncores)
    K.INCAR_TEMPLATE = (BASE_TEMPLATE if functional == "PBEsol"
                        else BASE_TEMPLATE.replace("GGA    =  PS", "IVDW   =  12"))
    K.STRUCTURES[name] = (w / "relax", sc, SYMPREC)
    K.BASE = w / "phonon"
    K.run_one(name, "gamma")
    fc_dir = K.BASE / name / "gamma_k111"
    if centered:
        nac_primitive.BORN = w / "born"
        nac_primitive.CASES = {name: fc_dir}
        nac_primitive.main()
        nac_dir = fc_dir / "prim_NAC"
    else:
        nac_all.BORN = w / "born"
        nac_all.FC = {name: (fc_dir, f"QHA s={s:.3f}")}
        nac_all.main()
        nac_dir = fc_dir / "nac"
    mesh = thermo(name, nac_dir)
    K.log(f"{name} s={s:.3f}: DONE (NAC min freq {parse_bands_min_freq(nac_dir / f'{name}.bands'):.2f} cm^-1, "
          f"thermo q-mesh {mesh})")
    (w / "DONE").touch()


def main():
    K.N_WORKERS = int(sys.argv[1])
    K.PROGRESS_FILE = HERE / "progress.txt"
    mode = sys.argv[2] if len(sys.argv) > 2 else ""
    if mode == "pm":
        tasks = [(n, s) for n in STRUCTURES for s in STRUCTURES[n][4] if n in PM_STRUCTURES or (n, s) in REFRESH]
    elif mode in ("tight", "tight_relax"):
        # optional NAME ... after the mode: structures in that order (default: TIGHT)
        tasks = [(n, s) for n in (sys.argv[3:] or TIGHT) for s in STRUCTURES[n][4]]
    else:
        tasks = [(n, s) for n in STRUCTURES if n not in TIGHT for s in STRUCTURES[n][4]]
    # tight_relax: relaxations only, one at a time with N_WORKERS MPI ranks (cheap 9-atom cells)
    run = {"pm": task_pm, "tight": task_tight, "": task,
           "tight_relax": lambda n, s: relax_tight(n, s, HERE / n / f"v{s:.3f}" / "relax", K.N_WORKERS)}[mode]
    marker = {"pm": ("DONE_pm", "task_pm.lock"), "tight_relax": ("relax/DONE", "task_relax.lock"),
              "tight": ("DONE_lf", "task_lf.lock")}.get(mode, ("DONE", "task.lock"))
    K.log(f"=== QHA {mode or 'main'} [{os.uname().nodename} pid {os.getpid()}], {K.N_WORKERS}x{K.NCORES_PER_JOB} cores, "
          f"{len(tasks)} tasks in queue ===")
    for name, s in tasks:
        w = HERE / name / f"v{s:.3f}"
        w.mkdir(parents=True, exist_ok=True)
        done, lock = w / marker[0], w / marker[1]
        if done.exists() or not claim(lock):
            continue
        try:
            run(name, s)
            if mode == "tight_relax":
                lock.unlink()
        except Exception as e:
            K.log(f"{name} s={s:.3f} [{mode or 'main'}]: CRASHED: {e}; lock released")
            traceback.print_exc()
            lock.unlink(missing_ok=True)
    K.log(f"=== QHA [{os.uname().nodename} pid {os.getpid()}] finished ===")


if __name__ == "__main__":
    main()
