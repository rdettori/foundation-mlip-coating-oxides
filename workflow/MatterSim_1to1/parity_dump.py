"""Dec 23: per-component force data for the force-correlation figure of Paper_MatterSim (4 oxides x 4 potentials).
For each oxide, the first NCONF random configurations at 0.04 A of the DFT set against the potential's training
functional: quartz SiO2_quartz_lf (PBE+D3; the potentials carry the same D3), the other three the PBE-equilibrium
sets <BASE>_pbe (PBE forces, same displacements as the PBEsol sets). Forces relative to each method's own
undisplaced supercell, as in ms1to1.py parity / parity_pbe.
-> Paper_MatterSim/data/parity/<set>_<tag>.npz (f_ref, f_mlip in eV/A, symbols of the supercell atoms)
usage: MLIP=<ms|mace|7net|orb> python3 parity_dump.py [NCONF=30]   (in the env of that model)"""
import sys
from pathlib import Path

import numpy as np
from ase.io import read

import ms1to1 as M

NCONF = int(sys.argv[1]) if len(sys.argv) > 1 else 30
OUT = M.ROOT / "Paper_MatterSim/data/parity"
SETS = {"SiO2_quartz_lf": "SiO2_quartz", "GeO2_P42mnm_lf_pbe": "GeO2_P42mnm", "TiO2_I41amd_lfk_pbe": "TiO2_I41amd",
        "Ta2O5_C2c_lf_pbe": "Ta2O5_C2c"}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, material in SETS.items():
        w = M.AN / name
        files = [w / "forces" / f"rand_{i:03d}.npz" for i in range(NCONF)]
        files = [f for f in files if f.exists()]
        s = read(w / "supercell.vasp")
        f0 = np.load(w / "f_ref.npy")
        data = [np.load(f) for f in files]
        confs = []
        for d in data:
            a = s.copy(); a.positions = s.positions + d["disp"]; confs.append(a)
        res = M.evaluate([s] + confs, material)
        fr = np.array([d["force"] - f0 for d in data])
        fm = np.array([r[1] - res[0][1] for r in res[1:]])
        np.savez(OUT / f"{name}_{M.TAG}.npz", f_ref=fr, f_mlip=fm, symbols=np.array(s.get_chemical_symbols()))
        A, B = fr.ravel(), fm.ravel()
        print(f"{name} {M.TAG}: n={len(files)} rel.err {np.sqrt(np.mean((B - A) ** 2) / np.mean(A ** 2)):.3f} "
              f"scale {A.dot(B) / A.dot(A):.3f}", flush=True)


if __name__ == "__main__":
    main()
