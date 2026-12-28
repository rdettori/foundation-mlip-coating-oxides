"""PBE Born effective charges and eps_inf (VASP LEPSILON, DFPT) of the three PBEsol oxides at their PBE
equilibrium (PBE leg, Dec 1). Inputs as Born_PBEsol/prepare_born.py (conventional cell built as the phonon
cells, atoms in POTCAR species order, order.npy maps back; Gamma-centred mesh 0.03 1/A; ENCUT 800, EDIFF 1e-8,
LREAL .FALSE.) with GGA = PE; VASP environment as run_qha.vasp_env. Waits for the PBE relaxation (VASP/ISIF3_PBE/.../DONE).
Output: Born_PBE/<name>/ (OUTCAR, vasprun.xml with the Born charges; read by Anharmonic/kappa.py borninfo).
usage: python3 born_pbe.py NCORES NAME [NAME ...]
"""
import os
import sys
import time
import subprocess
import warnings
from pathlib import Path

import numpy as np
from ase.io import read, write

ROOT = Path("/home/rdettori/Projects/ET_Coatings")
sys.path.insert(0, str(ROOT / "Phonon_PBEsol_kconv"))
_argv = sys.argv; sys.argv = [sys.argv[0], "A"]
warnings.filterwarnings("ignore")
import run_kconv as K
sys.argv = _argv
sys.path.insert(0, str(ROOT / "Born_PBEsol"))
BASE = ROOT / "Born_PBE"
RELAX = {"GeO2_P42mnm": ROOT / "VASP/ISIF3_PBE/GeO2/P42mnm", "TiO2_I41amd": ROOT / "VASP/ISIF3_PBE/TiO2/I41amd",
         "Ta2O5_C2c": ROOT / "VASP/ISIF3_PBE/Ta2O5/C2c"}
VASP = "/home/rdettori/anaconda3/envs/vasp/bin/mpirun -n {n} /home/rdettori/Softwares/vasp.6.4.3/bin/vasp_std"


def vasp_env():
    """as QHA/run_qha.py: system libgfortran first. The conda env's activation prepends its own lib dir, whose newer
    libgfortran makes VASP 6.4.3 abort at start-up ("Missing comma between descriptors" in fock.F)."""
    env = dict(os.environ)
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env[v] = "1"
    env["LD_LIBRARY_PATH"] = "/usr/lib/x86_64-linux-gnu:" + env.get("LD_LIBRARY_PATH", "")
    return env


def log(msg):
    BASE.mkdir(exist_ok=True)
    with open(BASE / "progress.txt", "a") as fh:
        fh.write(f"[{time.strftime('%F %T')}] {msg}\n")


def prepare(name):
    src = ROOT / "Born_PBEsol" / name
    struct_dir = RELAX[name]
    _, _, conv = K.conventional_cell_and_path(read(struct_dir / "CONTCAR"), 1e-3)
    potcar_species = [l.split()[1].split("_")[0] for l in (struct_dir / "POTCAR").read_text().splitlines()
                      if l.strip().startswith(("PAW_PBE", "PAW "))]
    order = sorted(range(len(conv)), key=lambda i: potcar_species.index(conv[i].symbol))
    d = BASE / name
    d.mkdir(parents=True, exist_ok=True)
    write(d / "POSCAR", conv[order], format="vasp", direct=True, sort=False)
    np.save(d / "order.npy", np.array(order))
    incar = (src / "INCAR").read_text()
    assert incar.count("GGA    =  PS") == 1
    (d / "INCAR").write_text(incar.replace("GGA    =  PS", "GGA    =  PE"))
    (d / "POTCAR").write_bytes((struct_dir / "POTCAR").read_bytes())
    b = np.linalg.norm(conv.cell.reciprocal() * 2 * np.pi, axis=1)
    mesh = [max(1, int(np.ceil(x / K.K_SPACING_2PI))) for x in b]
    (d / "KPOINTS").write_text(f"Gamma-centered, 0.03 1/A\n0\nGamma\n{mesh[0]} {mesh[1]} {mesh[2]}\n0 0 0\n")
    log(f"{name}: prepared ({len(conv)} atoms, k-mesh {mesh}; PBEsol k-mesh {(src / 'KPOINTS').read_text().splitlines()[3]})")
    return d


def run(name, n):
    d = BASE / name
    if (d / "OUTCAR").exists() and "BORN EFFECTIVE CHARGES" in (d / "OUTCAR").read_text():
        return
    while not (RELAX[name] / "DONE").exists():
        time.sleep(60)
    d = prepare(name)
    t0 = time.time()
    for attempt in range(4):     # intermittent VASP/gfortran "Missing comma" crash at start-up: retry (as run_qha.run_vasp)
        with open(d / "vasp.out", "w") as fh:
            subprocess.run(VASP.format(n=n), shell=True, cwd=d, stdout=fh, stderr=subprocess.STDOUT,
                           env=vasp_env())
        if "Missing comma" not in (d / "vasp.out").read_text():
            break
        log(f"{name}: 'Missing comma' start-up crash, retry {attempt + 1}")
    ok = (d / "OUTCAR").exists() and "BORN EFFECTIVE CHARGES" in (d / "OUTCAR").read_text()
    log(f"{name}: {'OK' if ok else 'FAILED'} ({time.time() - t0:.0f}s, {n} ranks)")


if __name__ == "__main__":
    nc = int(sys.argv[1])
    for nm in sys.argv[2:]:
        run(nm, nc)
