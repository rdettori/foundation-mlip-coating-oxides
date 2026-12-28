"""Cubic-cutoff scan on the full dataset: at each cutoff, joint FC2+FC3 fit by
(a) OLS and (b) elastic net at the 5-fold-CV optimal alpha; then RTA kappa
(Gamma-acoustic fix applied) on a fixed q-mesh. kappa is accepted only where
OLS and enet agree and it is stable with cutoff.

Usage: python3 scan.py NAME QDIR CUT [CUT ...]   (QDIR: existing kappa/<q-mesh> dir
       providing rta.in / BORNINFO); env NPROC (MPI ranks for anphon), NTHREADS (alm),
       RAND=a:b (only random configurations rand_a..rand_{b-1}: data-size subsets, or the
       +/-u pairs of extend_random.py --pairs; output dirs/json get the suffix _ra-b),
       METHODS=ols,enet (default both; enet CV costs ~5 h at 6 A for quartz, OLS ~1 h),
       FIXFC2=1 (harmonic part fixed to fit/joint_ols/NAME.xml, or FIXFC2=path.xml: only FC3 is
       fitted and regularized, and anphon uses that FC2; output dirs/json get the suffix _ffc2 (+ env FFC2TAG).
       Needed where the FC2 comes from the joint fit: there enet also shrinks FC2, which can
       soften acoustic branches, e.g. Ta2O5 4.5 A, 28 -> 2.5 cm^-1 at one q-point)
"""
import os
import re
import sys
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
from ase.io import read

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, "/home/rdettori/Projects/ET_Coatings/Alamode_convergence")
from alamode_lib import write_alm_in
import fit_cubic as F

HERE = Path(__file__).parent
MPIRUN = "/home/rdettori/anaconda3/envs/alamode/bin/mpirun"
ANPHON = "/home/rdettori/Softwares/alamode/_build/anphon/anphon"
NPROC = os.environ.get("NPROC", "48")
# Dec 1: inside a taskset (the MLIP chains share etic01 by socket) Open MPI 4.1 binds the ranks to whole sockets,
# ignoring the mask; --bind-to none keeps them inside the inherited affinity. MKL_NUM_THREADS=1 below: the chains
# export MKL_NUM_THREADS=NT for the MLIP, which anphon (MKL-threaded) would inherit for every MPI rank
BIND = ["--bind-to", "none"] if len(os.sched_getaffinity(0)) < os.cpu_count() else []
NT = int(os.environ.get("NTHREADS", "48"))
RAND = os.environ.get("RAND")
METHODS = os.environ.get("METHODS", "ols,enet").split(",")
assert set(METHODS) <= {"ols", "enet"}, METHODS
FIXFC2 = os.environ.get("FIXFC2")


def kappa(name, xml_rel, qdir, tag, fc2xml=None):
    w = HERE / name
    src = w / "kappa" / qdir
    k = w / "kappa" / "scan" / f"{tag}_{qdir}"
    k.mkdir(parents=True, exist_ok=True)
    shutil.copy(src / "BORNINFO", k / "BORNINFO")
    txt = re.sub(r"FCSXML\s*=\s*\S+", lambda m: f"FCSXML = {w / xml_rel}", (src / "rta.in").read_text())
    if fc2xml:
        txt = re.sub(r"\n[ \t]*FC2XML\s*=\s*\S+", "", txt)
        txt = re.sub(r"(FCSXML\s*=\s*\S+)", lambda m: f"{m.group(1)}\n  FC2XML = {fc2xml}", txt)
    (k / "rta.in").write_text(txt)
    subprocess.run([MPIRUN, *BIND, "-n", NPROC, ANPHON, "rta.in"], cwd=k, stdout=open(k / "rta.log", "w"),
                   stderr=subprocess.STDOUT, env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"), check=True)
    subprocess.run(["python3", str(HERE / "kappa_fix.py"), str(k / f"{name}.result"), str(k / f"{name}.kl")],
                   capture_output=True, check=True)
    d = np.loadtxt(k / f"{name}.kl_fixed")
    row = d[np.argmin(np.abs(d[:, 0] - 300))]
    return np.diag(row[1:10].reshape(3, 3))


def main():
    name, qdir, cuts = sys.argv[1], sys.argv[2], [float(c) for c in sys.argv[3:]]
    w = HERE / name
    info = json.loads((w / "setup.json").read_text())
    s = read(w / "supercell.vasp")
    dfset = (w / "fit/harm/DFSET").read_text()
    idx, sfx = None, ""
    if RAND:
        a, b = (int(x) for x in RAND.split(":"))
        idx, sfx = range(a, b), f"_r{a}-{b}"
    n_rand = F.dfset(w, "rand", w / f"fit/scan_rand{sfx}.DFSET", idx)
    if idx is not None and n_rand < len(idx):
        print(f"{name}: WARNING only {n_rand}/{len(idx)} of rand_{a:03d}..rand_{b - 1:03d} exist", flush=True)
    dfset += (w / f"fit/scan_rand{sfx}.DFSET").read_text()
    fix, fc2fix = [], None
    if FIXFC2:
        fc2fix = (w / "fit/joint_ols" / f"{name}.xml") if FIXFC2 == "1" else Path(FIXFC2)
        assert fc2fix.exists(), fc2fix
        # FFC2TAG (Nov 19): extra suffix for tests with another FC2 file, so production _ffc2 outputs are kept
        fix, sfx = [f"FC2XML = {fc2fix}"], sfx + "_ffc2" + os.environ.get("FFC2TAG", "")
    rows = []
    for c in cuts:
        for method in METHODS:
            d = w / "fit" / f"scan_{method}_c{c:g}{sfx}"
            d.mkdir(parents=True, exist_ok=True)
            (d / "DFSET").write_text(dfset)
            extra, alpha = [], None
            if method == "enet":
                write_alm_in(d / "alm_cv.in", name, "optimize", s, info["kd"], norder=2, cubic_cutoff_ang=c,
                             dfset="DFSET", extra_optimize_lines=["LMODEL = enet", "CV = 5", "CV_NALPHA = 20",
                                                                  "L1_RATIO = 1.0", "STANDARDIZE = 1"] + fix)
                log = F.alm(d, "alm_cv.in", threads=NT)
                alpha = float(re.search(r"Minimum CVSCORE at alpha\s*=\s*(\S+)", log).group(1))
                cv = np.loadtxt(d / f"{name}.cvscore")
                extra = ["LMODEL = enet", "CV = 0", f"L1_ALPHA = {alpha:.6e}", "STANDARDIZE = 1"]
            write_alm_in(d / "alm_opt.in", name, "optimize", s, info["kd"], norder=2, cubic_cutoff_ang=c,
                         dfset="DFSET", extra_optimize_lines=extra + fix)
            log = F.alm(d, "alm_opt.in", threads=NT)
            nfree = int(re.search(r"Number of free\s+ANHARM3 FCs\s*:\s*(\d+)", log).group(1))
            nz = re.search(r"Number of non-zero\s+ANHARM3 FCs\s*:\s*(\d+)", log)
            if fc2fix:
                assert "FC2XML is given" in log, "alm did not fix FC2"
            k = kappa(name, f"fit/scan_{method}_c{c:g}{sfx}/{name}.xml", qdir, f"{method}_c{c:g}{sfx}", fc2fix)
            r = dict(cutoff=c, method=method, n_random=n_rand, rand=RAND, fc2_fixed=str(fc2fix) if fc2fix else None, n_free_fc3=nfree, n_nonzero_fc3=int(nz.group(1)) if nz else nfree,
                     alpha=alpha, cv_valid_err=float(cv[:, 3].min()) if method == "enet" else None,
                     kappa300_diag=np.round(k, 3).tolist())
            rows.append(r)
            print(f"{name} [{n_rand} random{', FC2 fixed' if fc2fix else ''}] cut {c:4.1f} {method:4s}: FC3 {r['n_nonzero_fc3']:6d}/{nfree:6d}"
                  f"{'' if alpha is None else f'  alpha {alpha:.2e}'} -> kappa(300 K) diag {np.round(k, 2)}", flush=True)
            (w / f"scan_{qdir}{sfx}.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
