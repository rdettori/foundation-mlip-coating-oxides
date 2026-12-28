"""Dec 9 (user approval, option 1): anatase WITHOUT the nonanalytic correction (NONANALYTIC = 0) on 17x17x17 for
every model. Copy of run_anatase_na2.py (Dec 3, NONANALYTIC = 2), which is kept as the record.

Why NONANALYTIC = 0 (diag_nac/README.md, "Dec 9"): both anphon treatments (2 and 3) make the lowest TA branch soft or
imaginary near Gamma over large parts of the off-axis directions, for every model; with 0 the acoustic velocities
agree with the relaxed-ion elastic tensor in all 80 directions tested (0.97-1.23), and 13^3 -> 17^3 changes kappa_P
by <= 3 %. Cost: no LO-TO splitting. Results file locked on write (two drivers, one per socket).
usage: python3 run_anatase_na0.py [NPROC] [MODEL ...] -> coherent/anatase_na0/, anatase_na0_kc2/,
       results_anatase_na0.json (same layout as the NA2 run; tags end in _q17x17x17_na0)

Original (Dec 3) docstring:

Why: with NONANALYTIC = 3 (Ewald) anphon makes the lowest anatase TA branch imaginary near Gamma along [100]/[110]
for every model, DFT included; NONANALYTIC = 2 reproduces the relaxed-ion elastic velocities, and 13^3 and 17^3
agree within 5 % (diag_nac/README.md). GeO2, quartz and Ta2O5 keep NONANALYTIC = 3.

What: stock anphon 2.0.2 for the 8 Table III fits of each model (ols/enet x cutoff 4, 4.5, 5, 5.5 A; random
configurations 0-90; FC2 fixed to the joint harmonic fit), same force constants and BORNINFO as Table III,
NONANALYTIC = 2, q-mesh 17x17x17, KAPPA_COHERENT = 1, ISOTOPE = 0, 50-1000 K. Then the production fit (ols, 5 A)
again at 300 K with KAPPA_COHERENT = 2 and the near-degenerate-pair correction of run_coherent2_kc2.py.
Production fits of all models first, then the other seven fits. Missing models (PBE until its data is complete)
are skipped; rerun to add them (finished runs are reused).

usage (alamode env python, pinned by the caller): python3 run_anatase_na2.py [NPROC] [MODEL ...]
  -> coherent/anatase_na2/<dataset>/<run>_q17x17x17_na2/        (KAPPA_COHERENT = 1, full T grid)
     coherent/anatase_na2_kc2/<dataset>/<run>_q17x17x17_na2/    (production fit, 300 K, corrected)
     coherent/results_anatase_na2.json[model][run], [model]["kc2"]
"""
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime

import numpy as np

import run_coherent2 as c2
import run_coherent2_kc2 as kc2

AN, HERE, MODELS = c2.AN, c2.HERE, c2.MODELS
DS = "TiO2_I41amd_lfk"
MESH = "17 17 17"
TAGSUF = "_q17x17x17_na0"
OUT = HERE / "anatase_na0"
OUT_KC2 = HERE / "anatase_na0_kc2"
PROD = "ols_c5_r0-90_ffc2_q9x9x9"
FITS = [PROD] + [f"{m}_c{c}_r0-90_ffc2_q9x9x9" for m in ("ols", "enet") for c in ("4", "4.5", "5", "5.5")
                 if f"{m}_c{c}" != "ols_c5"]
FN = HERE / "results_anatase_na0.json"


def log(msg):
    with open(HERE / "progress.txt", "a") as f:
        f.write(f"[{datetime.now():%F %T}] {os.uname().nodename}: anatase_na0 {msg}\n")


def tag_of(run):
    return run.rsplit("_q", 1)[0] + TAGSUF


def run_kc1(d, run, nproc):
    src = AN / d / "kappa/scan" / run
    out = OUT / d / tag_of(run)
    t = c2.to_v2((src / "rta.in").read_text(), MESH)
    assert t.count("NONANALYTIC = 3") == 1
    t = t.replace("NONANALYTIC = 3", "NONANALYTIC = 0")
    prefix = c2.re.search(r"PREFIX\s*=\s*(\S+)", t).group(1)
    if not (out / f"{prefix}.kl_coherent").exists():
        out.mkdir(parents=True, exist_ok=True)
        shutil.copy(src / "BORNINFO", out / "BORNINFO")
        (out / "kappa.in").write_text(t)
        log(f"start {d}/{tag_of(run)}")
        t0 = datetime.now()
        bind = ["--bind-to", "none"] if len(os.sched_getaffinity(0)) < os.cpu_count() else []
        subprocess.run([c2.MPIRUN, *bind, "-n", str(nproc), c2.ANPHON, "kappa.in"], cwd=out,
                       stdout=open(out / "kappa.log", "w"), stderr=subprocess.STDOUT,
                       env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"),
                       check=True)
        log(f"wall {(datetime.now() - t0).total_seconds():.0f} s, {nproc} ranks: {d}/{tag_of(run)}")
    kp, kc = c2.table(out / f"{prefix}.kl", False), c2.table(out / f"{prefix}.kl_coherent", True)
    p, c = np.diag(kp[300.0]), np.diag(kc[300.0])
    log(f"done {d}/{tag_of(run)}: 300 K kappa_P diag {p.round(3).tolist()}, kappa_C diag {c.round(4).tolist()}, "
        f"C/(P+C) {(c / (p + c)).round(3).tolist()}")
    return dict(source=str(src), mesh=MESH, nonanalytic=0,
                kappa_P={f"{T:g}": m.round(6).tolist() for T, m in kp.items()},
                kappa_C={f"{T:g}": m.round(6).tolist() for T, m in kc.items()})


def save(m, key, res):
    import fcntl
    with open(str(FN) + ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        results = json.loads(FN.read_text()) if FN.exists() else {}
        results.setdefault(m, {})[key] = res
        FN.write_text(json.dumps(results, indent=1))
        fcntl.flock(lk, fcntl.LOCK_UN)


def main():
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    models = [m for m in (sys.argv[2:] or list(MODELS))
              if all((AN / (DS + MODELS[m]) / "kappa/scan" / r / "rta.in").exists() for r in FITS)]
    log(f"start: models {models}, mesh {MESH}, NONANALYTIC = 0")
    kc2.OUT, kc2.OUT2 = OUT, OUT_KC2       # kc2.run_one reads OUT/<d>/<tag>/kappa.in, writes OUT2/<d>/<tag>/
    for stage in ("prod", "rest"):
        for m in models:
            d = DS + MODELS[m]
            for run in (FITS[:1] if stage == "prod" else FITS[1:]):
                try:
                    save(m, run, run_kc1(d, run, nproc))
                    if run == PROD:
                        save(m, "kc2", kc2.run_one(d, tag_of(run), nproc))
                except Exception as e:
                    log(f"FAILED {d}/{run}: {e!r}")
    log(f"run_anatase_na0 {models}: end")


if __name__ == "__main__":
    main()
