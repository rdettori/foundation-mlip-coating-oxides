import os
import subprocess
import time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

BASE = Path(__file__).parent
PROGRESS_FILE = BASE / "progress.txt"
VASP_BIN = "/home/rdettori/Softwares/vasp.6.4.3/bin/vasp_std"
NCORES = 16
N_WORKERS = 8

STRUCTS = [
    "GeO2/P3-121", "GeO2/P4-12-12", "GeO2/P42mnm", "GeO2/Pbcn", "GeO2/Pnnm",
    "Ta2O5/C121", "Ta2O5/C2c", "Ta2O5/Pmmm",
    "TiO2/I41amd", "TiO2/P42mnm",
]


def log(msg):
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(PROGRESS_FILE, "a") as f:
        f.write(line + "\n")


def relax_one(name):
    rundir = BASE / name
    env = dict(os.environ)
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[var] = "1"
    cmd = f"/home/rdettori/anaconda3/envs/vasp/bin/mpirun -n {NCORES} {VASP_BIN}"
    t0 = time.time()
    with open(rundir / "vasp.out", "w") as fh:
        res = subprocess.run(cmd, shell=True, cwd=rundir, stdout=fh,
                              stderr=subprocess.STDOUT, env=env)
    elapsed = time.time() - t0
    contcar = rundir / "CONTCAR"
    ok = res.returncode == 0 and contcar.exists() and contcar.stat().st_size > 0
    return name, ok, elapsed


def main():
    log(f"=== PBEsol ENCUT=800 relaxation, {len(STRUCTS)} structures, "
        f"{N_WORKERS} workers x {NCORES} cores ===")
    with ThreadPoolExecutor(max_workers=N_WORKERS) as ex:
        futures = {ex.submit(relax_one, s): s for s in STRUCTS}
        for fut in as_completed(futures):
            name, ok, elapsed = fut.result()
            log(f"{name}: {'OK' if ok else 'FAILED'} ({elapsed:.0f}s)")
    log("=== all relaxations finished ===")


if __name__ == "__main__":
    main()
