"""Near-degenerate-pair correction of kappa_C for the fc3swap runs with KAPPA_COHERENT = 2 (inputs copied from the PBE
runs of v2_kc2T and v2_kc2), identical to run_coherent2_kc2.run_one_tgrid: the elements of pairs closer than 1e-7 Ry
(the damping-averaging group tolerance of 2.0.2) are moved from kappa_C to kappa_P. Writes summary.json (per
temperature, diagonal components) and pairs_lt1cm.npz, then deletes the .kc_elem file. Only runs whose log says
"Job finished" are processed.
usage: python3 correct_kc2.py"""
import json
import re
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

sys.path.insert(0, "/home/rdettori/Projects/ET_Coatings/Anharmonic/coherent")
from run_coherent2 import table
from run_coherent2_kc2 import TOL

HERE = Path(__file__).resolve().parent

for elem in sorted(HERE.glob("*/*/*.kc_elem")):
    out = elem.parent
    if "Job finished" not in (out / "kappa.log").read_text() or (out / "summary.json").exists():
        continue
    t = (out / "kappa.in").read_text()
    prefix = re.search(r"PREFIX\s*=\s*(\S+)", t).group(1)
    mesh = re.search(r"&kpoint\s*\n\s*2\s*\n\s*([0-9 ]+)\n", t).group(1).strip()
    nk = int(np.prod([int(x) for x in mesh.split()]))
    with h5py.File(out / f"{prefix}.kappa.h5") as h:
        w = h["scattering/3ph/frequencies"][:]
    a = pd.read_csv(elem, sep=r"\s+", comment="#", header=None, usecols=[0, 1, 3, 4, 5, 8]).to_numpy()
    T, ax, i1, i2, ik, el = a[:, 0], a[:, 1].astype(int), a[:, 2].astype(int), a[:, 3].astype(int), a[:, 4].astype(int), a[:, 5]
    dw = np.abs(w[ik - 1, i1 - 1] - w[ik - 1, i2 - 1])
    kp, kc = table(out / f"{prefix}.kl", False), table(out / f"{prefix}.kl_coherent", True)
    res = dict(mesh=mesh, nk=nk, tol_cm=TOL, T={})
    for temp in sorted(kp):
        if temp < 1:
            continue
        m = np.isclose(T, temp)
        P, C = np.diag(kp[temp]), np.diag(kc[temp])
        S = np.array([el[m & (ax == c) & (dw < TOL)].sum() / nk for c in (1, 2, 3)])
        Csum = np.array([el[m & (ax == c)].sum() / nk for c in (1, 2, 3)])
        assert np.allclose(Csum, C, rtol=2e-3, atol=2e-4), (out, temp, Csum, C)
        res["T"][f"{temp:g}"] = dict(kappa_P=P.tolist(), kappa_C=C.tolist(), moved=S.tolist(),
                                     kappa_P_corr=(P + S).tolist(), kappa_C_corr=(C - S).tolist())
    keep = dw < 1.0
    np.savez_compressed(out / "pairs_lt1cm.npz", T=T[keep], axis=ax[keep], i1=i1[keep], i2=i2[keep], ik=ik[keep],
                        dw=dw[keep], elem=el[keep], nk=nk)
    (out / "summary.json").write_text(json.dumps(res, indent=1))
    elem.unlink()
    r3 = res["T"]["300"]
    print(f"{out.relative_to(HERE)}: 300 K moved {np.round(r3['moved'], 4).tolist()}, "
          f"kappa_C_corr {np.round(r3['kappa_C_corr'], 4).tolist()}")
