"""LREAL = .FALSE. rerun of the quartz 4x4x3 harmonic set that kappa.py uses as FC2XML
(PBE_D3/phonon/sc443/SiO2_quartz/gamma_k111, LREAL = Auto).

Same code path as the original (PBE_D3/pipeline.py phonons_and_nac -> run_kconv.run_one,
Gamma rung, vasp_gam): same relaxed structure, symprec, supercell, ALM patterns, 0.02 A,
EDIFF 1e-7, reference forces subtracted; LREAL = .FALSE. is the only change. Output in
PBE_D3/phonon_lf/sc443/SiO2_quartz/gamma_k111 (+ nac). Checks afterwards that the INCAR
differs from the original only in LREAL and that every DFSET displacement is identical.
(Anatase needs no rerun: anphon accepts the QHA tight s=1.000 LREAL = .FALSE. 4x4x2 set,
whose structure differs from the cubic one by < 0.15% in cell, 0.001 A rms in positions.)

Usage: python3 run_fc2_lf.py N_WORKERS
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path("/home/rdettori/Projects/ET_Coatings")
sys.path.insert(0, str(ROOT / "Phonon_PBEsol_kconv"))
sys.path.insert(0, str(ROOT / "Born_PBEsol"))
import run_kconv as K
import nac_all

NAME, SC = "SiO2_quartz", (4, 4, 3)
OLD = ROOT / "PBE_D3/phonon/sc443" / NAME / "gamma_k111"
NEW = ROOT / "PBE_D3/phonon_lf/sc443" / NAME / "gamma_k111"


def dfset_disp(path):
    rows = [l.split() for l in path.read_text().splitlines() if l.strip() and not l.lstrip().startswith("#")]
    return np.array([[float(x) for x in r[:3]] for r in rows])


def main():
    K.N_WORKERS = int(sys.argv[1])
    K.PROGRESS_FILE = Path(__file__).parent / "progress.txt"
    K.VASP_CMD = K.VASP_CMD.replace("vasp_std", "vasp_gam")
    t = K.INCAR_TEMPLATE.replace("GGA    =  PS", "IVDW   =  12").replace("LREAL  =  Auto", "LREAL  = .FALSE.")
    assert "IVDW" in t and "GGA" not in t and "LREAL  = .FALSE." in t
    K.INCAR_TEMPLATE = t
    K.STRUCTURES[NAME] = (ROOT / "PBE_D3/relax" / NAME, SC, 1e-3)
    K.BASE = NEW.parent.parent
    K.log(f"=== {NAME} sc443 harmonic set, LREAL = .FALSE. ({K.N_WORKERS}x{K.NCORES_PER_JOB} cores) ===")
    K.run_one(NAME, "gamma")
    if not (NEW / f"{NAME}.bands").exists():
        raise RuntimeError(f"{NEW}: run_one did not finish")
    old_in = [l for l in (OLD / "INCAR").read_text().splitlines()]
    new_in = [l for l in (NEW / "INCAR").read_text().splitlines()]
    diff = [(a, b) for a, b in zip(old_in, new_in) if a != b]
    assert len(old_in) == len(new_in) and diff == [("LREAL  =  Auto", "LREAL  = .FALSE.")], diff
    d_old, d_new = dfset_disp(OLD / "DFSET"), dfset_disp(NEW / "DFSET")
    assert d_old.shape == d_new.shape and np.allclose(d_old, d_new, atol=1e-8), "DFSET displacements differ"
    nac_all.BORN = ROOT / "PBE_D3/born"
    nac_all.FC = {NAME: (NEW, "Gamma, sc (4, 4, 3), LREAL = .FALSE.")}
    nac_all.main()
    K.log(f"{NAME} sc443 LREAL = .FALSE.: done, INCAR differs only in LREAL, {len(d_new)} DFSET rows identical; NAC in {NEW / 'nac'}")


if __name__ == "__main__":
    main()
