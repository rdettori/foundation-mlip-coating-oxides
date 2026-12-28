"""PBE equilibrium structures of the three PBEsol oxides (user request, Dec 1: PBE leg of the uMLIP comparison,
so that the MLIPs, trained on PBE-level data, can be compared with a reference of the same functional).

Start: the PBEsol ISIF3 CONTCAR (VASP/ISIF3_PBEsol/<compound>/<sg>), symmetrised with refine_symmetry (symprec
1e-3, atom order kept). INCAR: the PBEsol one with GGA = PE as the only physical change (POTCARs are PAW_PBE in
both); ENCUT 800, EDIFF 1e-8, LREAL .FALSE. as before. k-mesh: the same divisions, Gamma-centred (as the tight
QHA relaxations and Mechanics). ISIF = 3 passes restarted from CONTCAR (fresh plane-wave basis at the new cell),
EDIFFG tightened every pass (relax_tight logic: with EDIFFG < 0 VASP stops on forces only), until
max|F| < 0.5 meV/A, |P| < 0.1 kB and deviatoric stress < 0.03 kB. This is tighter than the PBEsol ISIF3 runs
(EDIFFG -1e-2); the supercell sets subtract the residual forces of the undisplaced supercell in any case.

Output: VASP/ISIF3_PBE/<compound>/<sg> (POSCAR, CONTCAR, OUTCAR, INCAR, KPOINTS, POTCAR, passes.txt,
relax.json, DONE), the layout of VASP/ISIF3_PBEsol, so the existing drivers can point to it.
usage: python3 relax_pbe.py NCORES NAME [NAME ...]   (NAME: GeO2_P42mnm | TiO2_I41amd | Ta2O5_C2c)
"""
import re
import sys
import json
import shutil
from pathlib import Path

import numpy as np
from ase.io import read, write
from ase.spacegroup.symmetrize import refine_symmetry

ROOT = Path("/home/rdettori/Projects/ET_Coatings")
sys.path.insert(0, str(ROOT / "QHA"))
import run_qha as Q                     # run_vasp, deviatoric_kB, K (run_kconv)

HERE = Path(__file__).parent
Q.K.PROGRESS_FILE = HERE / "progress.txt"
SRC = {"GeO2_P42mnm": "GeO2/P42mnm", "TiO2_I41amd": "TiO2/I41amd", "Ta2O5_C2c": "Ta2O5/C2c"}
F_MEV, P_KB, DEV_KB = 0.5, 0.1, 0.03


def pressure_kB(d):
    return float(re.findall(r"external pressure =\s*(\S+)", (d / "OUTCAR").read_text())[-1])


def relax(name, ncores, passes=8):
    src = ROOT / "VASP/ISIF3_PBEsol" / SRC[name]
    d = ROOT / "VASP/ISIF3_PBE" / SRC[name]
    if (d / "DONE").exists():
        return
    d.mkdir(parents=True, exist_ok=True)
    if (d / "CONTCAR").exists() and (d / "CONTCAR").stat().st_size > 0:
        shutil.copy(d / "CONTCAR", d / "POSCAR")
    else:
        a = read(src / "CONTCAR")
        sym0 = a.get_chemical_symbols()
        refine_symmetry(a, symprec=1e-3)
        assert a.get_chemical_symbols() == sym0
        write(d / "POSCAR", a, format="vasp", direct=True, sort=False)
    shutil.copy(src / "POTCAR", d / "POTCAR")
    kp = (src / "KPOINTS").read_text().splitlines()
    (d / "KPOINTS").write_text("\n".join([kp[0], "0", "Gamma", kp[3], "0 0 0", ""]))
    for i in range(passes):
        incar = (src / "INCAR").read_text()
        ediffg = max(1e-3 * 0.25 ** i, 2e-5)
        for key, val in (("GGA", "PE"), ("ISIF", "3"), ("EDIFFG", f"-{ediffg:.1E}"), ("SYMPREC", "1E-05"),
                         ("NSW", "200"), ("LWAVE", ".FALSE."), ("LCHARG", ".FALSE.")):
            incar, n = re.subn(rf"(?m)^{key}\s*=.*$", f"{key:6s} =  {val}", incar)
            assert n == 1, key
        (d / "INCAR").write_text(incar)
        try:
            Q.run_vasp(d, ncores)
        except RuntimeError:
            if "ZBRENT: fatal error in bracketing" not in (d / "vasp.out").read_text():
                raise
        fmax = 1000 * np.abs(read(d / "OUTCAR", index=-1).get_forces()).max()
        p, dev = pressure_kB(d), Q.deviatoric_kB(d)
        with open(d / "passes.txt", "a") as fh:
            fh.write(f"pass {i + 1} (EDIFFG -{ediffg:.1E}): max|F| {fmax:.3f} meV/A, P {p:+.3f} kB, deviatoric {dev:.3f} kB, "
                     f"V {read(d / 'CONTCAR').get_volume():.4f} A^3\n")
        if fmax < F_MEV and abs(p) < P_KB and dev < DEV_KB:
            break
        shutil.copy(d / "CONTCAR", d / "POSCAR")
    else:
        raise RuntimeError(f"{d}: not converged after {passes} passes")
    out = read(d / "CONTCAR")
    v_pbesol = read(src / "CONTCAR").get_volume()
    e0 = float([l for l in (d / "OSZICAR").read_text().splitlines() if "F=" in l][-1].split("E0=")[1].split()[0])
    info = dict(E0_eV=e0, V_A3=out.get_volume(), V_PBEsol_A3=v_pbesol, dV_rel=out.get_volume() / v_pbesol - 1,
                cellpar=out.cell.cellpar().tolist(), cellpar_PBEsol=read(src / "CONTCAR").cell.cellpar().tolist(),
                nat=len(out), max_force_meV=fmax, pressure_kB=p, deviatoric_kB=dev, passes=i + 1)
    (d / "relax.json").write_text(json.dumps(info, indent=1))
    (d / "DONE").touch()
    Q.K.log(f"{name} PBE: relaxed in {i + 1} passes, V {info['V_A3']:.4f} A^3 ({100 * info['dV_rel']:+.2f}% vs PBEsol), "
            f"max|F| {fmax:.2f} meV/A, P {p:+.2f} kB, deviatoric {dev:.3f} kB")


if __name__ == "__main__":
    nc = int(sys.argv[1])
    for nm in sys.argv[2:]:
        relax(nm, nc)
