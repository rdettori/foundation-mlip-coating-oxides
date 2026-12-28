"""Three-phonon linewidths of the DFT reference along the band paths of Fig. 1 (Dec 23, user request: dispersion with
a linewidth band for each mode, next to the coherent-conductivity discussion of Paper_MatterSim).

ALAMODE 2.0.2, MODE = selfenergy, KPMODE = 1 (every path point is a target, off-mesh targets evaluated exactly on the
integration mesh). Force constants, Born charges, long-range treatment (anatase NONANALYTIC = 0), Ewald precision and
the Table 3 conductivity runs; integration mesh = the scan mesh of SI Table S1 (anatase 9x9x9: linewidths within 10%,
mostly 5%, of 17x17x17 at a test point, 5x cheaper; the dense meshes cost about 3 min per q-point); the path is that of the PBEsol
(PBE+D3 for quartz) dispersion of Fig. 1, with NPTS points per segment. Temperatures 300 and 1000 K.
Output: <case>/<PREFIX>.selfenergy.h5 (linewidth = full width 2 Gamma, cm^-1).
usage (any python3): python3 run_lw_path.py [NPROC=8] [CASE ...]"""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path("/home/rdettori/Projects/ET_Coatings")
C = ROOT / "Anharmonic/coherent"
ANPHON = "/home/rdettori/Softwares/src/alamode-2.0.2/_build/anphon/anphon"
MPIRUN = "/home/rdettori/anaconda3/envs/alamode/bin/mpirun"
NPTS = 15
CASES = {  # Table 3 run directory, band-path input of Fig. 1, integration mesh
    "quartz": (C / "v2_kc2/SiO2_quartz_lf/ols_c5_r0-300_q16x16x15", ROOT / "Paper/data/phon/quartz/bands.in", "10 10 9"),
    "GeO2": (C / "v2_kc2/GeO2_P42mnm_lf/ols_c5.5_ffc2_q17x17x26", ROOT / "PBE_ref/phon/GeO2/PBEsol/bands.in", "11 11 16"),
    "anatase": (C / "anatase_na0/TiO2_I41amd_lfk/ols_c5_r0-90_ffc2_q17x17x17_na0", ROOT / "PBE_ref/phon/anatase/PBEsol/bands.in", "9 9 9"),
    "Ta2O5": (C / "v2_kc2/Ta2O5_C2c_lf/ols_c4.5_ffc2_q11x11x13", ROOT / "PBE_ref/phon/Ta2O5/PBEsol/bands.in", "7 7 9"),
}


def make_input(case):
    run, bands, mesh = CASES[case]
    t = (run / "kappa.in").read_text()
    t = re.sub(r"MODE\s*=\s*\w+", "MODE = selfenergy", t)
    t = re.sub(r"TMIN\s*=.*", "TMIN = 300; TMAX = 1000; DT = 700", t)
    path = re.search(r"&kpoint\s*\n(.*?)\n\s*/", bands.read_text(), re.S).group(1).splitlines()
    assert path[0].strip() == "1", (case, path[0])
    segs = [re.sub(r"\d+\s*$", str(NPTS), l.rstrip()) for l in path[1:] if l.strip()]
    t = re.sub(r"&kpoint.*?\n/", "&kpoint\n  1\n" + "\n".join(segs) + "\n/", t, flags=re.S)
    t = re.sub(r"&kappa.*?\n/\n?", "", t, flags=re.S)
    t += f"\n&selfenergy\n  KMESH = {mesh}\n  BRANCHES = all\n  LINEWIDTH = 1\n/\n"
    out = HERE / case
    out.mkdir(exist_ok=True)
    (out / "selfenergy.in").write_text(t)
    if (run / "BORNINFO").exists():
        shutil.copy(run / "BORNINFO", out / "BORNINFO")
    return out


def main():
    args = sys.argv[1:]
    nproc = int(args.pop(0)) if args and args[0].isdigit() else 8
    for case in args or list(CASES):
        out = make_input(case)
        bind = ["--bind-to", "none"] if len(os.sched_getaffinity(0)) < os.cpu_count() else []
        subprocess.run(["nice", "-n", "19", MPIRUN, *bind, "-n", str(nproc), ANPHON, "selfenergy.in"], cwd=out,
                       stdout=open(out / "selfenergy.log", "w"), stderr=subprocess.STDOUT, check=True,
                       env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"))
        print("done", case, flush=True)


if __name__ == "__main__":
    main()
