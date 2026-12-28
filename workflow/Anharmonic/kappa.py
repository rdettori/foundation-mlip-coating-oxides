"""Lattice thermal conductivity (anphon MODE = RTA, 3-phonon scattering) with NAC.

FCSXML = fit/joint_ols (FC2+FC3 of the cubic supercell); FC2XML replaces the
harmonic part by the converged larger-supercell harmonic FCs used in the
stability analysis (reference-force corrected). &cell, masses and the Born
source are taken from that structure's verified NAC setup (true primitive cell
for centered lattices). Born charges are re-mapped onto anphon's primitive
atoms by Cartesian position for every run (atom order follows FCSXML).

Usage: python3 kappa.py NAME D [D ...]   (D = q-mesh density in A: n_i = ceil(D/|a_i|))
       env NPROC = MPI ranks (default 48)
"""
import os
import re
import sys
import subprocess
from pathlib import Path

import numpy as np
from ase.io import read

ROOT = Path("/home/rdettori/Projects/ET_Coatings")
HERE = Path(__file__).parent
ANPHON = "/home/rdettori/Softwares/alamode/_build/anphon/anphon"
MPIRUN = "/home/rdettori/anaconda3/envs/alamode/bin/mpirun"
EXTRACT = "/home/rdettori/Softwares/alamode/tools/extract.py"
A = ROOT / "PBE_D3/d3_split/all"

CASES = {  # name: (NAC template dir, FC2XML or None, Born dir)
    "SiO2_quartz": (ROOT / "PBE_D3/phonon/sc443/SiO2_quartz/gamma_k111/nac",
                    ROOT / "PBE_D3/phonon/sc443/SiO2_quartz/gamma_k111/SiO2_quartz.xml",
                    ROOT / "PBE_D3/born/SiO2_quartz"),
    "GeO2_P42mnm": (A / "Phonon_PBEsol_kconv_GeO2_P42mnm_half_k222/GeO2_P42mnm/total_minus_ref/NAC",
                    None,                                    # cubic supercell (3,3,4) > harmonic (2,2,3)
                    ROOT / "Born_PBEsol/GeO2_P42mnm"),
    "TiO2_I41amd": (A / "Phonon_PBEsol_supercell_sc442_TiO2_I41amd_gamma_k111/TiO2_I41amd/total_minus_ref/NAC",
                    A / "Phonon_PBEsol_supercell_sc442_TiO2_I41amd_gamma_k111/TiO2_I41amd/total_minus_ref/TiO2_I41amd.xml",
                    ROOT / "Born_PBEsol/TiO2_I41amd"),
    "Ta2O5_C2c":   (A / "Phonon_PBEsol_kconv_Ta2O5_C2c_half_k222/Ta2O5_C2c/total_minus_ref/NAC",
                    A / "Phonon_PBEsol_kconv_Ta2O5_C2c_half_k222/Ta2O5_C2c/total_minus_ref/Ta2O5_C2c.xml",
                    ROOT / "Born_PBEsol/Ta2O5_C2c"),
}
# NAME_lf (run_cubic.py: same configurations, LREAL = .FALSE.): same NAC template, FC2XML and
# Born source as NAME, so that kappa(NAME_lf) - kappa(NAME) isolates the change in the cubic data
for _n in list(CASES):
    CASES[_n + "_lf"] = CASES[_n]
# anatase production cubic set (3x3x2 + 2x2x1 k-mesh): harmonic part from its own joint fit
# (k-converged), not from the Gamma-only 4x4x2 FC2 (soft by 5-14 cm^-1 below 170 cm^-1)
CASES["TiO2_I41amd_lfk"] = (CASES["TiO2_I41amd"][0], None, CASES["TiO2_I41amd"][2])
# quartz production: the .FALSE. 4x4x3 FC2 (Nov 7) instead of the Auto one (the Auto-vs-.FALSE. cubic-data
# comparison used CASES["SiO2_quartz"] for both; it is done, see compare_lreal.py)
_Q = ROOT / "PBE_D3/phonon_lf/sc443/SiO2_quartz/gamma_k111"
CASES["SiO2_quartz_lf"] = (_Q / "nac", _Q / "SiO2_quartz.xml", ROOT / "PBE_D3/born/SiO2_quartz")
# Ta2O5 production (Nov 11): FC2 of its own joint fit (same 1x3x3 supercell as the harmonic set, Gamma-only
# validated by the k-check) instead of the LREAL = Auto half-k FC2; the template only provides &cell/masses
CASES["Ta2O5_C2c_lf"] = (CASES["Ta2O5_C2c"][0], None, CASES["Ta2O5_C2c"][2])
TEMPS = "TMIN = 50; TMAX = 1000; DT = 50"


def blocks(template_text):
    gen = re.search(r"&general\n(.*?)\n/", template_text, re.S).group(1)
    keep = [l for l in gen.splitlines() if re.match(r"\s*(NKD|KD|MASS)\s*=", l)]
    cell = re.search(r"&cell.*?\n/", template_text, re.S).group(0)
    m = re.search(r"&cell\s*\n\s*(\S+)\s*\n(.*?)\n/", template_text, re.S)
    lat_ang = np.array([[float(x) for x in l.split()] for l in m.group(2).strip().splitlines()])
    return keep, cell, lat_ang


def anphon_input(name, mode, keep, cell, kpoint, fc2xml, extra=()):
    gen = [f"  PREFIX = {name}", f"  MODE = {mode}", f"  FCSXML = {HERE / name / 'fit/joint_ols' / (name + '.xml')}"]
    if fc2xml:
        gen.append(f"  FC2XML = {fc2xml}")
    gen += [f"  {e}" for e in extra] + keep
    return "&general\n" + "\n".join(gen) + "\n/\n\n" + cell + "\n\n&kpoint\n" + kpoint + "\n/\n"


def run(d, inp, nproc):
    env = dict(os.environ, OMP_NUM_THREADS="1")
    with open(d / (Path(inp).stem + ".log"), "w") as fh:
        subprocess.run([MPIRUN, "-n", str(nproc), ANPHON, inp], cwd=d, stdout=fh, stderr=subprocess.STDOUT,
                       env=env, check=True)
    return (d / (Path(inp).stem + ".log")).read_text()


def borninfo(log, lat_ang, born_dir):
    blk = re.search(r"Atomic positions in the primitive cell \(fractional\):\s*\n(.*?)\n\s*\n", log, re.S).group(1)
    frac = np.array([[float(x) for x in l.split()[1:4]] for l in blk.strip().splitlines()])
    cart = frac @ lat_ang
    raw = subprocess.run(["python3", EXTRACT, "--VASP", str(born_dir / "POSCAR"), "--get", "born",
                          str(born_dir / "vasprun.xml")], capture_output=True, text=True).stdout.split()
    v = np.array(raw, dtype=float); eps, z = v[:9].reshape(3, 3), v[9:].reshape(-1, 3, 3)
    pos = read(born_dir / "POSCAR")
    fb, inv = pos.get_scaled_positions(), np.linalg.inv(pos.cell[:])
    idx = []
    for r in cart:
        dist = np.abs((fb - r @ inv + .5) % 1 - .5).max(axis=1); j = int(dist.argmin())
        if dist[j] > 1e-3:
            raise RuntimeError(f"unmatched primitive atom at {r} (min dist {dist[j]:.1e})")
        idx.append(j)
    lines = [" ".join(f"{x:14.8f}" for x in row) for row in eps]
    for j in idx:
        lines += [" ".join(f"{x:14.8f}" for x in row) for row in z[j]]
    return "\n".join(lines) + "\n", len(idx)


def kappa_300(kl):
    d = np.loadtxt(kl)
    row = d[np.argmin(np.abs(d[:, 0] - 300))]
    k = row[1:10].reshape(3, 3)
    return np.diag(k)  # works for .kl and .kl_fixed (comment lines skipped)


def main():
    name, dens = sys.argv[1], [float(x) for x in sys.argv[2:]]
    nproc = int(os.environ.get("NPROC", 48))
    tdir, fc2xml, born_dir = CASES[name]
    keep, cell, lat = blocks((tdir / "anphon_bands.in").read_text())
    base = HERE / name / "kappa"; base.mkdir(parents=True, exist_ok=True)

    # dry run (no NAC) only to read anphon's primitive atom list for the Born mapping
    d0 = base / "atoms"; d0.mkdir(exist_ok=True)
    (d0 / "dry.in").write_text(anphon_input(name, "phonons", keep, cell, "  1\n  G 0 0 0 X 0.5 0 0 2", fc2xml))
    born_text, nprim = borninfo(run(d0, "dry.in", 1), lat, born_dir)

    for D in dens:
        mesh = [max(1, int(np.ceil(D / np.linalg.norm(a)))) for a in lat]
        d = base / f"q{mesh[0]}x{mesh[1]}x{mesh[2]}"; d.mkdir(exist_ok=True)
        (d / "BORNINFO").write_text(born_text)
        (d / "rta.in").write_text(anphon_input(name, "RTA", keep, cell, f"  2\n  {mesh[0]} {mesh[1]} {mesh[2]}", fc2xml,
                                               extra=("NONANALYTIC = 3", "BORNINFO = BORNINFO", "BORNSYM = 1", TEMPS)))
        run(d, "rta.in", nproc)
        # anphon keeps Gamma acoustic modes at tiny positive omega with ~0 linewidth (infinite lifetime):
        # always report the kappa_fix.py value (those three modes removed), as scan.py does
        subprocess.run(["python3", str(HERE / "kappa_fix.py"), str(d / f"{name}.result"), str(d / f"{name}.kl")],
                       capture_output=True, check=True)
        k0, k = kappa_300(d / f"{name}.kl"), kappa_300(d / f"{name}.kl_fixed")
        print(f"{name:12s} q-mesh {mesh} ({nprim} atoms/prim): kappa(300 K) diag = "
              f"{k[0]:.2f} {k[1]:.2f} {k[2]:.2f} W/mK (Gamma-acoustic fix; raw anphon "
              f"{k0[0]:.2f} {k0[1]:.2f} {k0[2]:.2f})", flush=True)


if __name__ == "__main__":
    main()
