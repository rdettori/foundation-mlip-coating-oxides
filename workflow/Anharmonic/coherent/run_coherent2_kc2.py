"""Dec 2: near-degenerate-pair correction of the 2.0.2 population/coherent partition (diag_degen/README.md).

Stock 2.0.2 merges modes into one transport block (block-trace Peierls term, pair excluded from kappa_C) only when
their frequencies agree within 1e-6 cm^-1 (degeneracy_utils.h, transport_block_tol_cm). Symmetry-enforced pairs
in our inputs are split by ~1e-5 cm^-1 (GeO2: rutile zone-boundary faces, symmetry lines), so they enter kappa_C
with dw/Gamma ~ 1e-4 and an arbitrary in-pair basis: kappa_P + kappa_C is unchanged, the split is not.
Here every v2 run is repeated at 300 K with KAPPA_COHERENT = 2 (element file), and the elements of pairs in one
damping-averaging group of 2.0.2 (|dw| < 1e-7 Ry = 0.011 cm^-1, find_degenerate_groups) are moved from kappa_C
to kappa_P, which is what the block trace does when the block tolerance equals the group tolerance (equal
lifetimes inside a group). Frequencies from the run's .kappa.h5 (full precision, irreducible k as in .kc_elem).

usage (alamode env python, pinned by the caller): python3 run_coherent2_kc2.py [NPROC] [MODEL ...]
  -> coherent/v2_kc2/<dataset>/<tag>/ (kc_elem deleted after parsing; pairs with |dw| < 1 cm^-1 kept in
     pairs_lt1cm.npz), coherent/results_v2_kc2.json[mat][model][tag]
KC2_TGRID=1 [KC2_MATS="GeO2 quartz"]: the full 50-1000 K grid of the v2 runs (denser meshes first)
  -> coherent/v2_kc2T/<dataset>/<tag>/, coherent/results_v2_kc2T.json[mat][model][tag]["T"][temperature]
"""
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import h5py
import numpy as np

from run_coherent2 import ANPHON, CASES, HERE, MODELS, MPIRUN, OUT, table

OUT2 = HERE / "v2_kc2"
TOL = 1.0e-7 * 109737.31568160    # 1e-7 Ry in cm^-1 (2.0.2 damping-averaging group tolerance)


def log(msg):
    with open(HERE / "progress.txt", "a") as f:
        f.write(f"[{datetime.now():%F %T}] {os.uname().nodename}: v2kc2 {msg}\n")


def run_one(ds, tag, nproc, mesh=None):
    src = OUT / ds / tag
    t = (src / "kappa.in").read_text()
    if mesh:     # third mesh (KC2_MESH3): the production input with another q-mesh
        t, n = re.subn(r"(&kpoint\s*\n\s*2\s*\n)\s*[0-9 ]+\n", rf"\g<1>  {mesh}\n", t)
        assert n == 1
        tag = f"{tag.rsplit('_q', 1)[0]}_q{mesh.replace(' ', 'x')}"
    out = OUT2 / ds / tag
    prefix = re.search(r"PREFIX\s*=\s*(\S+)", t).group(1)
    nk = int(np.prod([int(x) for x in re.search(r"&kpoint\s*\n\s*2\s*\n\s*([0-9 ]+)\n", t).group(1).split()]))
    if not (out / "summary.json").exists():
        t, n1 = re.subn(r"TMIN = 50; TMAX = 1000; DT = 50", "TMIN = 300; TMAX = 300; DT = 50", t)
        t, n2 = re.subn(r"KAPPA_COHERENT = 1", "KAPPA_COHERENT = 2", t)
        assert n1 == 1 and n2 == 1
        out.mkdir(parents=True, exist_ok=True)
        shutil.copy(src / "BORNINFO", out / "BORNINFO")
        (out / "kappa.in").write_text(t)
        log(f"start {ds}/{tag}{' (third mesh)' if mesh else ''}")
        t0 = datetime.now()
        bind = ["--bind-to", "none"] if len(os.sched_getaffinity(0)) < os.cpu_count() else []
        subprocess.run([MPIRUN, *bind, "-n", str(nproc), ANPHON, "kappa.in"], cwd=out, stdout=open(out / "kappa.log", "w"),
                       stderr=subprocess.STDOUT, env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                                                          OPENBLAS_NUM_THREADS="1"), check=True)
        with h5py.File(out / f"{prefix}.kappa.h5") as h:
            w = h["scattering/3ph/frequencies"][:]
        # columns: T, a, a, is, js, ik_irred, omega1, omega2, re, im (diagonal components only)
        a = np.loadtxt(out / f"{prefix}.kc_elem", comments="#", usecols=(1, 3, 4, 5, 8))
        ax, i1, i2, ik = (a[:, c].astype(int) for c in range(4))
        el = a[:, 4]
        dw = np.abs(w[ik - 1, i1 - 1] - w[ik - 1, i2 - 1])
        kp, kc = table(out / f"{prefix}.kl", False)[300.0], table(out / f"{prefix}.kl_coherent", True)[300.0]
        P, C = np.diag(kp), np.diag(kc)
        S = np.array([el[(ax == c) & (dw < TOL)].sum() / nk for c in (1, 2, 3)])
        G = np.array([el[(ax == c) & (dw >= TOL) & (dw < 0.1)].sum() / nk for c in (1, 2, 3)])
        Csum = np.array([el[ax == c].sum() / nk for c in (1, 2, 3)])
        keep = dw < 1.0
        np.savez_compressed(out / "pairs_lt1cm.npz", axis=ax[keep], i1=i1[keep], i2=i2[keep], ik=ik[keep], dw=dw[keep],
                            elem=el[keep], nk=nk)
        mv = (dw < TOL) & (el != 0)
        res = dict(mesh=re.search(r"&kpoint\s*\n\s*2\s*\n\s*([0-9 ]+)\n", t).group(1).strip(), nk=nk, tol_cm=TOL,
                   kappa_P=P.tolist(), kappa_C=C.tolist(), elem_sum_check=Csum.tolist(), moved=S.tolist(),
                   between_tol_and_0p1cm=G.tolist(), kappa_P_corr=(P + S).tolist(), kappa_C_corr=(C - S).tolist(),
                   n_pair_records_moved=int(mv.sum()), max_dw_moved=float(dw[mv].max()) if mv.any() else 0.0,
                   wall_s=(datetime.now() - t0).total_seconds())
        assert np.allclose(Csum, C, rtol=2e-3, atol=2e-4), (Csum, C)
        (out / "summary.json").write_text(json.dumps(res, indent=1))
        (out / f"{prefix}.kc_elem").unlink()
    res = json.loads((out / "summary.json").read_text())
    P, C = np.array(res["kappa_P_corr"]), np.array(res["kappa_C_corr"])
    log(f"done {ds}/{tag}: moved {np.round(res['moved'], 4).tolist()} W/mK; corrected 300 K kappa_P "
        f"{P.round(3).tolist()}, kappa_C {C.round(4).tolist()}, C/(P+C) {(C / (P + C)).round(3).tolist()}")
    return res


def run_one_tgrid(ds, tag, nproc):
    """Dec 2 (user approval of a kappa_C(T) figure): the same correction on the full 50-1000 K grid of the v2 run."""
    import pandas as pd
    src = OUT / ds / tag
    out = OUT2T / ds / tag
    t = (src / "kappa.in").read_text()
    prefix = re.search(r"PREFIX\s*=\s*(\S+)", t).group(1)
    mesh = re.search(r"&kpoint\s*\n\s*2\s*\n\s*([0-9 ]+)\n", t).group(1).strip()
    nk = int(np.prod([int(x) for x in mesh.split()]))
    if not (out / "summary.json").exists():
        t, n2 = re.subn(r"KAPPA_COHERENT = 1", "KAPPA_COHERENT = 2", t)
        assert n2 == 1 and "TMIN = 50; TMAX = 1000; DT = 50" in t
        out.mkdir(parents=True, exist_ok=True)
        shutil.copy(src / "BORNINFO", out / "BORNINFO")
        (out / "kappa.in").write_text(t)
        log(f"start T-grid {ds}/{tag}")
        t0 = datetime.now()
        bind = ["--bind-to", "none"] if len(os.sched_getaffinity(0)) < os.cpu_count() else []
        subprocess.run([MPIRUN, *bind, "-n", str(nproc), ANPHON, "kappa.in"], cwd=out, stdout=open(out / "kappa.log", "w"),
                       stderr=subprocess.STDOUT, env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                                                          OPENBLAS_NUM_THREADS="1"), check=True)
        with h5py.File(out / f"{prefix}.kappa.h5") as h:
            w = h["scattering/3ph/frequencies"][:]
        a = pd.read_csv(out / f"{prefix}.kc_elem", sep=r"\s+", comment="#", header=None, usecols=[0, 1, 3, 4, 5, 8]).to_numpy()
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
            assert np.allclose(Csum, C, rtol=2e-3, atol=2e-4), (temp, Csum, C)
            res["T"][f"{temp:g}"] = dict(kappa_P=P.tolist(), kappa_C=C.tolist(), moved=S.tolist(),
                                         kappa_P_corr=(P + S).tolist(), kappa_C_corr=(C - S).tolist())
        keep = dw < 1.0
        np.savez_compressed(out / "pairs_lt1cm.npz", T=T[keep], axis=ax[keep], i1=i1[keep], i2=i2[keep], ik=ik[keep],
                            dw=dw[keep], elem=el[keep], nk=nk)
        res["wall_s"] = (datetime.now() - t0).total_seconds()
        (out / "summary.json").write_text(json.dumps(res, indent=1))
        (out / f"{prefix}.kc_elem").unlink()
    res = json.loads((out / "summary.json").read_text())
    r3 = res["T"]["300"]
    log(f"done T-grid {ds}/{tag}: {len(res['T'])} temperatures; 300 K moved {np.round(r3['moved'], 4).tolist()}, "
        f"corrected kappa_C {np.round(r3['kappa_C_corr'], 4).tolist()}")
    return res


OUT2T = HERE / "v2_kc2T"
MESH3 = {"GeO2": "17 17 26", "quartz": "16 16 15", "anatase": "13 13 13", "Ta2O5": "11 11 13"}


def main():
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 12
    models = sys.argv[2:] or list(MODELS)
    tgrid = os.environ.get("KC2_TGRID") == "1"            # full temperature grid (results_v2_kc2T.json)
    mats = os.environ.get("KC2_MATS", "").split() or list(CASES)
    v2 = json.loads((HERE / "results_v2.json").read_text())
    fn = HERE / ("results_v2_kc2T.json" if tgrid else "results_v2_kc2.json")
    if os.environ.get("KC2_MESH3") == "1":       # 300 K convergence check on a third, denser mesh
        for mat, mesh in MESH3.items():
            if mat not in mats:
                continue
            ds, runs, meshes = CASES[mat]
            for m in models:
                for tag, r in v2.get(mat, {}).get(m, {}).items():
                    if r["mesh"] != meshes[0]:
                        continue
                    try:
                        res = run_one(ds + MODELS[m], tag, nproc, mesh=mesh)
                    except Exception as e:
                        log(f"FAILED third mesh {ds + MODELS[m]}/{tag}: {e!r}")
                        continue
                    results = json.loads(fn.read_text()) if fn.exists() else {}
                    results.setdefault(mat, {}).setdefault(m, {})[f"{tag.rsplit('_q', 1)[0]}_q{mesh.replace(' ', 'x')}"] = res
                    fn.write_text(json.dumps(results, indent=1))
        log(f"run_coherent2_kc2 third mesh {models} {mats}: end")
        return
    for imesh in (1, 0) if tgrid else (0, 1):
        for mat, (ds, runs, meshes) in CASES.items():
            if imesh >= len(meshes) or mat not in mats:
                continue
            for m in models:
                for tag, r in v2.get(mat, {}).get(m, {}).items():
                    if r["mesh"] != meshes[imesh]:
                        continue
                    try:
                        res = (run_one_tgrid if tgrid else run_one)(ds + MODELS[m], tag, nproc)
                    except Exception as e:
                        log(f"FAILED {ds + MODELS[m]}/{tag}: {e!r}")
                        continue
                    results = json.loads(fn.read_text()) if fn.exists() else {}
                    results.setdefault(mat, {}).setdefault(m, {})[tag] = res
                    fn.write_text(json.dumps(results, indent=1))
    log(f"run_coherent2_kc2 {models}{' T-grid ' + str(mats) if tgrid else ''}: end")


if __name__ == "__main__":
    main()
