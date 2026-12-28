"""Fit harmonic + cubic force constants from the run_cubic.py data.

  fit/harm        harmonic FCs of the cubic supercell, OLS on the 0.02 A patterns
  fit/cubic_ols   cubic FCs, OLS on the random configurations, FC2 fixed (FC2XML)
  fit/joint_ols   FC2 + FC3 fitted together by OLS on all data (preferred)
  fit/cubic_cv    elastic net (FC2+FC3) with 5-fold cross-validation on the joint data,
                  as an overfitting check on the OLS solution (--cv)

All forces have the undisplaced-supercell (reference) forces subtracted.
Usage: python3 fit_cubic.py NAME [--cv]
"""
import re
import sys
import json
import subprocess
from pathlib import Path

import numpy as np
from ase.io import read

ROOT = Path("/home/rdettori/Projects/ET_Coatings")
sys.path.insert(0, str(ROOT / "Alamode_convergence"))
from alamode_lib import write_alm_in, write_dfset

ALM = "/home/rdettori/Softwares/alamode/_build/alm/alm"
HERE = Path(__file__).parent


def dfset(w, prefix, path, idx=None):
    """idx: optional range/set of tag numbers to keep (e.g. range(75): rand_000..rand_074)."""
    f_ref = np.load(w / "f_ref.npy")
    files = sorted((w / "forces").glob(f"{prefix}_*.npz"))
    if idx is not None:
        files = [f for f in files if int(f.stem.split("_")[1]) in idx]
    data = [np.load(f) for f in files]
    write_dfset(path, [d["disp"] for d in data], [d["force"] - f_ref for d in data])
    return len(files)


def alm(d, inp, threads=16):
    with open(d / (Path(inp).stem + ".log"), "w") as fh:
        r = subprocess.run([ALM, inp], cwd=d, stdout=fh, stderr=subprocess.STDOUT,
                           env={"OMP_NUM_THREADS": str(threads), "PATH": "/usr/bin:/bin"})
    if r.returncode:
        raise RuntimeError(f"alm failed in {d}")
    return (d / (Path(inp).stem + ".log")).read_text()


def fit_error(log):
    m = re.findall(r"Fitting error \(%\)\s*:\s*(\S+)", log)
    return float(m[-1]) if m else float("nan")


def main():
    name, do_cv = sys.argv[1], "--cv" in sys.argv
    w = HERE / name
    info = json.loads((w / "setup.json").read_text())
    s = read(w / "supercell.vasp")
    kd, cut = info["kd"], info["cubic_cutoff"]
    fit = w / "fit"
    res = {}

    d = fit / "harm"; d.mkdir(parents=True, exist_ok=True)
    n = dfset(w, "harm", d / "DFSET")
    write_alm_in(d / "alm_opt.in", name, "optimize", s, kd, norder=1, dfset="DFSET")
    res["harm_fit_error_%"] = fit_error(alm(d, "alm_opt.in"))
    res["harm_configs"] = n

    d = fit / "cubic_ols"; d.mkdir(parents=True, exist_ok=True)
    n = dfset(w, "rand", d / "DFSET")
    write_alm_in(d / "alm_opt.in", name, "optimize", s, kd, norder=2, cubic_cutoff_ang=cut, dfset="DFSET",
                 extra_optimize_lines=[f"FC2XML = ../harm/{name}.xml"])
    res["cubic_ols_fit_error_%"] = fit_error(alm(d, "alm_opt.in"))
    res["random_configs"] = n

    # joint OLS of FC2 + FC3 on all data (patterns + random): the one-sided 0.02 A
    # patterns carry a cubic response that a harmonic-only fit absorbs into FC2
    d = fit / "joint_ols"; d.mkdir(parents=True, exist_ok=True)
    (d / "DFSET").write_text((fit / "harm" / "DFSET").read_text() + (fit / "cubic_ols" / "DFSET").read_text())
    write_alm_in(d / "alm_opt.in", name, "optimize", s, kd, norder=2, cubic_cutoff_ang=cut, dfset="DFSET")
    res["joint_ols_fit_error_%"] = fit_error(alm(d, "alm_opt.in"))

    if do_cv:
        d = fit / "cubic_cv"; d.mkdir(parents=True, exist_ok=True)
        (d / "DFSET").write_text((fit / "joint_ols" / "DFSET").read_text())
        write_alm_in(d / "alm_cv.in", name, "optimize", s, kd, norder=2, cubic_cutoff_ang=cut, dfset="DFSET",
                     extra_optimize_lines=["LMODEL = enet", "CV = 5",
                                           "CV_NALPHA = 30", "L1_RATIO = 1.0", "STANDARDIZE = 1"])
        log = alm(d, "alm_cv.in", threads=24)
        m = re.search(r"Minimum CVSCORE at (?:L1_)?alpha\s*=\s*(\S+)", log, re.I)
        res["cv_best_alpha"] = float(m.group(1)) if m else None
        cv = np.loadtxt(d / f"{name}.cvscore")      # alpha, train mean, train std, valid mean, valid std
        res["cv_valid_err_min"] = float(cv[:, 3].min())
        res["cv_valid_err_smallest_alpha"] = float(cv[np.argmin(cv[:, 0]), 3])
    (fit / "summary.json").write_text(json.dumps(res, indent=1))
    print(f"{name}: {res}", flush=True)


if __name__ == "__main__":
    main()
