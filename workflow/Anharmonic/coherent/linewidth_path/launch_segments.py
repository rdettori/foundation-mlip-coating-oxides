"""Launch a linewidth-path run (inputs from run_lw_path.py) as one anphon process with OpenMP threads.

Dec 23. In ALAMODE 2.0.2 the off-mesh targets of MODE = selfenergy (ModeAnalysis::print_selfenergy_offmesh,
AnharmonicCore::calc_damping_tetrahedron_at) are parallelised with OpenMP only: every MPI rank repeats the whole
loop. The first runs (mpirun -n 8..40, OMP_NUM_THREADS = 1) therefore ran at single-core speed. Here: mpirun -n 1,
OMP_NUM_THREADS = NTHREADS, pinned with taskset to CPUS.

SEG = all: the whole path, in <case>/ (output <case>/<PREFIX>.selfenergy.h5).
SEG = N:   path segment N only (1-based, order of <case>/selfenergy.in), in <case>/segNN/. figs.py concatenates the
           segment files in path order. Same mesh, force constants and temperatures as the full input.
Run inside the alamode conda env.
usage: python3 launch_segments.py CASE SEG NTHREADS CPUS"""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ANPHON = "/home/rdettori/Softwares/src/alamode-2.0.2/_build/anphon/anphon"
MPIRUN = "/home/rdettori/anaconda3/envs/alamode/bin/mpirun"


def main():
    case, seg, nthreads, cpus = sys.argv[1:]
    full = (HERE / case / "selfenergy.in").read_text()
    if seg == "all":
        out = HERE / case
    else:
        s = int(seg)
        lines = re.search(r"&kpoint\s*\n\s*1\s*\n(.*?)\n\s*/", full, re.S).group(1).splitlines()
        lines = [l for l in lines if l.strip()]
        out = HERE / case / f"seg{s:02d}"
        out.mkdir(exist_ok=True)
        t = re.sub(r"&kpoint.*?\n/", "&kpoint\n  1\n" + lines[s - 1] + "\n/", full, flags=re.S)
        (out / "selfenergy.in").write_text(t)
        if (HERE / case / "BORNINFO").exists():
            shutil.copy(HERE / case / "BORNINFO", out / "BORNINFO")
    p = subprocess.Popen(["taskset", "-c", cpus, "nice", "-n", "19", MPIRUN, "--bind-to", "none", "-n", "1",
                          ANPHON, "selfenergy.in"], cwd=out, stdout=open(out / "selfenergy.log", "w"),
                         stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True,
                         env=dict(os.environ, OMP_NUM_THREADS=nthreads, MKL_NUM_THREADS="1"))
    print(case, seg, "pid", p.pid, "threads", nthreads, "cpus", cpus, flush=True)


if __name__ == "__main__":
    main()
