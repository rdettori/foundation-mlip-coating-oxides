"""Dec 25: three-phonon kappa with the PBE harmonic part and the cubic force constants of each potential.

Purpose (Paper_MatterSim, paragraph after Fig. fig:linewidth): the linewidth ratios Gamma_pot / Gamma_PBE include the
effect of the softer frequencies of the potentials. Here everything but the cubic force constants is PBE: cell,
positions, FC2 (joint fit), Born charges, NAC, mesh, temperatures and &kappa settings are those of the PBE run, and
FC3FILE points to the cubic constants of the potential. Then
    Gamma(PBE fc2 + pot fc3) / Gamma(PBE)        = effect of the cubic constants alone
    Gamma(pot) / Gamma(PBE fc2 + pot fc3)        = effect of the harmonic part (softening) on the linewidths.

anphon maps the supercell of every FC file onto the primitive cell of FCSFILE with a tolerance of 1e-4 in fractional
coordinates, and the internal positions of each potential differ from PBE by more than that. The FC3 file of the
potential is therefore copied with its <Structure> block replaced by that of the PBE file (same supercell, same atom
order and species, checked below together with the <Symmetry> block); the FC3 values are not touched, and anphon
builds the relative vectors of the triplets from the PBE positions. The FC3 file of each potential is the FCSFILE of
its own run on the same mesh.

Control runs ("pbe"): the PBE FC3 file passed through the same route must reproduce the PBE run.

usage: python3 run_fc3swap.py NPROC CPUS     (sequential; mpirun -n NPROC pinned with taskset to CPUS, nice 19)
-> fc3swap/<dataset>_pbefc2_<pot>fc3/<run>/  and progress.log
"""
import re
import shutil
import subprocess
import sys
import os
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path("/home/rdettori/Projects/ET_Coatings/Anharmonic/coherent")
OUT = HERE / "fc3swap"
ANPHON = "/home/rdettori/Softwares/src/alamode-2.0.2/_build/anphon/anphon"
MPIRUN = "/home/rdettori/anaconda3/envs/alamode/bin/mpirun"
POTS = ["pbe", "ms", "mace", "7net", "orb"]          # "pbe" = control
# (dataset, PBE run dir relative to HERE, run dir of the potentials with {m}) ; T-scan meshes first, then densest
RUNS = [
    ("GeO2_P42mnm_lf", "v2_kc2T/GeO2_P42mnm_lf_pbe/ols_c5.5_ffc2_q14x14x21", "v2_kc2T/GeO2_P42mnm_lf_{m}/ols_c5.5_ffc2_q14x14x21"),
    ("Ta2O5_C2c_lf", "v2/Ta2O5_C2c_lf_pbe/ols_c4.5_r0-150_ffc2_q9x9x11", "v2/Ta2O5_C2c_lf_{m}/ols_c4.5_r0-150_ffc2_q9x9x11"),
    ("TiO2_I41amd_lfk", "anatase_na0/TiO2_I41amd_lfk_pbe/ols_c5_r0-90_ffc2_q17x17x17_na0",
     "anatase_na0/TiO2_I41amd_lfk_{m}/ols_c5_r0-90_ffc2_q17x17x17_na0"),
    ("GeO2_P42mnm_lf", "v2_kc2/GeO2_P42mnm_lf_pbe/ols_c5.5_ffc2_q17x17x26", "v2_kc2/GeO2_P42mnm_lf_{m}/ols_c5.5_ffc2_q17x17x26"),
    ("Ta2O5_C2c_lf", "v2_kc2/Ta2O5_C2c_lf_pbe/ols_c4.5_r0-150_ffc2_q11x11x13", "v2_kc2/Ta2O5_C2c_lf_{m}/ols_c4.5_r0-150_ffc2_q11x11x13"),
]
CONTROL_RUNS = 3      # the control ("pbe") only on the first three (T-scan) runs


def log(msg):
    with open(OUT / "progress.log", "a") as f:
        f.write(f"[{datetime.now():%F %T}] {msg}\n")


def block(text, tag):
    i, j = text.index(f"<{tag}>"), text.index(f"</{tag}>") + len(f"</{tag}>")
    return i, j


def parse_structure(s):
    lat = np.array([[float(x) for x in re.search(rf"<a{i}>(.*?)</a{i}>", s).group(1).split()] for i in (1, 2, 3)])
    pos = re.findall(r'<pos index="(\d+)" element="(\w+)">(.*?)</pos>', s)
    return lat, [p[1] for p in pos], np.array([[float(x) for x in p[2].split()] for p in pos])


def transplant(fc3_src, pbe_xml, dest):
    """Copy fc3_src with the <Structure> block of pbe_xml; return (max |d frac|, max relative lattice change)."""
    a = Path(fc3_src).read_text()
    b = Path(pbe_xml).read_text()
    ia, ja = block(a, "Structure")
    ib, jb = block(b, "Structure")
    la, ea, xa = parse_structure(a[ia:ja])
    lb, eb, xb = parse_structure(b[ib:jb])
    assert ea == eb, "species or atom order differ"
    d = xa - xb
    d -= np.round(d)
    sa, sb = block(a, "Symmetry"), block(b, "Symmetry")
    assert a[sa[0]:sa[1]] == b[sb[0]:sb[1]], "translation tables differ"
    Path(dest).write_text(a[:ia] + b[ib:jb] + a[ja:])
    return float(abs(d).max()), float(abs(np.linalg.norm(la, axis=1) / np.linalg.norm(lb, axis=1) - 1).max())


def fcsfile(kappa_in):
    return re.search(r"(?m)^\s*FCSFILE\s*=\s*(\S+)", Path(kappa_in).read_text()).group(1)


def main():
    nproc, cpus = int(sys.argv[1]), sys.argv[2]
    OUT.mkdir(exist_ok=True)
    log(f"start: nproc {nproc}, cpus {cpus}")
    for n, (ds, pbe_run, pot_run) in enumerate(RUNS):
        pbe_dir = HERE / pbe_run
        pbe_in = (pbe_dir / "kappa.in").read_text()
        pbe_fcs = fcsfile(pbe_dir / "kappa.in")
        for pot in POTS:
            if pot == "pbe" and n >= CONTROL_RUNS:
                continue
            src_dir = HERE / pot_run.format(m=pot)
            fc3_src = fcsfile(src_dir / "kappa.in")
            out = OUT / f"{ds}_pbefc2_{pot}fc3" / Path(pbe_run).name
            prefix = f"{ds}_pbefc2_{pot}fc3"
            if (out / f"{prefix}.kappa.h5").exists():
                log(f"skip {out.relative_to(OUT)} (done)")
                continue
            out.mkdir(parents=True, exist_ok=True)
            dx, dl = transplant(fc3_src, pbe_fcs, out / f"fc3_{pot}_pbestructure.xml")
            t = re.sub(r"(?m)^(\s*PREFIX\s*=\s*)\S+", rf"\g<1>{prefix}", pbe_in)
            t, k = re.subn(r"(?m)^(\s*FC2FILE\s*=.*)$", rf"\1\n  FC3FILE = fc3_{pot}_pbestructure.xml", t)
            assert k == 1
            (out / "kappa.in").write_text(t)
            shutil.copy(pbe_dir / "BORNINFO", out / "BORNINFO")
            (out / "source.txt").write_text(f"PBE run: {pbe_dir}\nFC3 of {pot}: {fc3_src}\n"
                                            f"max |d frac| {dx:.2e}, max lattice change {dl:.2e}\n")
            log(f"run {out.relative_to(OUT)}: fc3 from {fc3_src}; max |dfrac| {dx:.1e}, lattice {dl:.1e}")
            r = subprocess.run(["taskset", "-c", cpus, "nice", "-n", "19", MPIRUN, "--bind-to", "none", "-n", str(nproc),
                                ANPHON, "kappa.in"], cwd=out, stdout=open(out / "kappa.log", "w"),
                               stderr=subprocess.STDOUT, env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"))
            ok = r.returncode == 0 and "Job finished" in (out / "kappa.log").read_text()
            log(f"{'done' if ok else 'FAILED'} {out.relative_to(OUT)} (rc {r.returncode})")
    log("end")


if __name__ == "__main__":
    main()
