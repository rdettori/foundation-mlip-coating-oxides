"""Dec 2: coherent (Wigner, SMA) and population conductivity with stock ALAMODE 2.0.2 (alamode2/README.md: it
fixes the three 1.5.0 problems of the appendix) for every model of the uMLIP paper: the DFT reference, PBE, and the
uMLIPs. Same force constants, FC2 fixing, Born charges, NAC (Ewald) and q-meshes as the Table III kappa runs
(<dataset>/kappa/scan/<run>/rta.in), converted to the 2.0.2 input (MODE = kappa, FCSFILE/FC2FILE, no NKD) with
PREC_EWALD = 1e-20 (removes the zone-corner Ewald jump, alamode2/README.md) and &kappa KAPPA_COHERENT = 1, ISOTOPE = 0.
kappa_P (PREFIX.kl) and kappa_C (PREFIX.kl_coherent) come from the same run, so kappa_C / (kappa_P + kappa_C) is
internally consistent. Production meshes for every model first, then the denser mesh (convergence of kappa_C).
Missing Table III runs (models or scans in progress) are skipped; rerun to add them.

usage: python3 run_coherent2.py [NPROC] [MODEL ...]     -> coherent/v2/<dataset>/<run>/, coherent/results_v2.json
run pinned by the caller (mpirun --bind-to none inside the inherited mask)
"""
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

AN = Path("/home/rdettori/Projects/ET_Coatings/Anharmonic")
HERE = AN / "coherent"
OUT = HERE / "v2"
ANPHON = "/home/rdettori/Softwares/src/alamode-2.0.2/_build/anphon/anphon"
MPIRUN = "/home/rdettori/anaconda3/envs/alamode/bin/mpirun"
MODELS = {"dft": "", "pbe": "_pbe", "ms": "_ms", "mace": "_mace", "7net": "_7net", "orb": "_orb"}
# material: (dataset, Table III run names to try in order, [production mesh, denser mesh])
CASES = {
    "anatase": ("TiO2_I41amd_lfk", ["ols_c5_r0-90_ffc2_q9x9x9"], ["9 9 9", "11 11 11"]),
    "quartz": ("SiO2_quartz_lf", ["ols_c5_r0-300_q10x10x9"], ["10 10 9", "13 13 12"]),
    "GeO2": ("GeO2_P42mnm_lf", ["ols_c5.5_ffc2_q11x11x16"], ["11 11 16", "14 14 21"]),
    "Ta2O5": ("Ta2O5_C2c_lf", ["ols_c4.5_ffc2_q7x7x9", "ols_c4.5_r0-150_ffc2_q7x7x9"], ["7 7 9", "9 9 11"]),
    # matched data size for the PBE anatase set (first 30 random configurations; production mesh only)
    "anatase_r30": ("TiO2_I41amd_lfk", ["ols_c5_r0-30_ffc2_q9x9x9"], ["9 9 9"]),
}
KC_ORDER = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)]   # 2.0.2 kl_coherent columns


def log(msg):
    with open(HERE / "progress.txt", "a") as f:
        f.write(f"[{datetime.now():%F %T}] {os.uname().nodename}: v2 {msg}\n")


def table(path, coherent):
    """{T: 3x3} from PREFIX.kl (xx xy xz yx yy yz zx zy zz) or PREFIX.kl_coherent (KC_ORDER)"""
    out = {}
    for line in path.read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        v = [float(x) for x in line.split()]
        m = np.zeros((3, 3))
        if coherent:
            for (i, j), x in zip(KC_ORDER, v[1:10]):
                m[i, j] = x
        else:
            m = np.array(v[1:10]).reshape(3, 3)
        out[v[0]] = m
    return out


def to_v2(t, mesh):
    t = re.sub(r"(?m)^(\s*)MODE\s*=\s*\S+", r"\1MODE = kappa", t)
    t = re.sub(r"(?m)^(\s*)FCSXML\s*=", r"\1FCSFILE =", t)
    t = re.sub(r"(?m)^(\s*)FC2XML\s*=", r"\1FC2FILE =", t)
    t = re.sub(r"(?m)^\s*NKD\s*=.*\n", "", t)
    t, n = re.subn(r"(?m)^(\s*BORNSYM\s*=.*)$", r"\1\n  PREC_EWALD = 1e-20", t)
    assert n == 1 and "NONANALYTIC = 3" in t and "PREC_EWALD = 1e-12" not in t
    t, n = re.subn(r"(&kpoint\s*\n\s*2\s*\n)\s*[0-9 ]+\n", rf"\g<1>  {mesh}\n", t)
    assert n == 1
    assert "&kappa" not in t and "&analysis" not in t
    return t.rstrip() + "\n\n&kappa\n  KAPPA_COHERENT = 1\n  ISOTOPE = 0\n/\n"


def run_one(ds, run, mesh, nproc):
    src = AN / ds / "kappa/scan" / run
    tag = run if mesh == run.split("_q")[-1].replace("x", " ") else f"{run.rsplit('_q', 1)[0]}_q{mesh.replace(' ', 'x')}"
    out = OUT / ds / tag
    prefix = re.search(r"PREFIX\s*=\s*(\S+)", (src / "rta.in").read_text()).group(1)
    if not (out / f"{prefix}.kl_coherent").exists():
        out.mkdir(parents=True, exist_ok=True)
        shutil.copy(src / "BORNINFO", out / "BORNINFO")
        (out / "kappa.in").write_text(to_v2((src / "rta.in").read_text(), mesh))
        log(f"start {ds}/{tag}")
        t0 = datetime.now()
        bind = ["--bind-to", "none"] if len(os.sched_getaffinity(0)) < os.cpu_count() else []
        subprocess.run([MPIRUN, *bind, "-n", str(nproc), ANPHON, "kappa.in"], cwd=out, stdout=open(out / "kappa.log", "w"),
                       stderr=subprocess.STDOUT, env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                                                          OPENBLAS_NUM_THREADS="1"), check=True)
        log(f"wall {(datetime.now() - t0).total_seconds():.0f} s, {nproc} ranks: {ds}/{tag}")
    kp, kc = table(out / f"{prefix}.kl", False), table(out / f"{prefix}.kl_coherent", True)
    p, c = np.diag(kp[300.0]), np.diag(kc[300.0])
    log(f"done {ds}/{tag}: 300 K kappa_P diag {p.round(3).tolist()}, kappa_C diag {c.round(4).tolist()}, "
        f"C/(P+C) {(c / (p + c)).round(3).tolist()}")
    return tag, dict(source=str(src), mesh=mesh, kappa_P={f"{T:g}": m.round(6).tolist() for T, m in kp.items()},
                     kappa_C={f"{T:g}": m.round(6).tolist() for T, m in kc.items()})


def main():
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 24
    models = sys.argv[2:] or list(MODELS)
    fn = HERE / "results_v2.json"
    results = json.loads(fn.read_text()) if fn.exists() else {}
    for imesh in (0, 1):
        for mat, (ds, runs, meshes) in CASES.items():
            if imesh >= len(meshes):
                continue
            for m in models:
                d = ds + MODELS[m]
                run = next((r for r in runs if (AN / d / "kappa/scan" / r / "rta.in").exists()), None)
                if run is None:
                    continue
                try:
                    tag, res = run_one(d, run, meshes[imesh], nproc)
                except Exception as e:
                    log(f"FAILED {d}/{run} mesh {meshes[imesh]}: {e!r}")
                    continue
                results = json.loads(fn.read_text()) if fn.exists() else {}
                results.setdefault(mat, {}).setdefault(m, {})[tag] = res
                fn.write_text(json.dumps(results, indent=1))
    log(f"run_coherent2 {models}: end")


if __name__ == "__main__":
    main()
