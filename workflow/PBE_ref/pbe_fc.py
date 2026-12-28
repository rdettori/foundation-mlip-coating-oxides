"""Force-constant fits and kappa templates of the PBE supercell sets (PBE leg, Dec 1; PBE_ref/README.md).

  fit NAME        fit/harm (all sets) and, for sets with random configurations (GeO2_P42mnm_lf_pbe), fit/cubic_ols
                  and fit/joint_ols on the random subset of the PBEsol joint fit, as fit_cubic.py / ms1to1 anharm
  templates NAME  kappa/<q>/rta.in + BORNINFO for every q-mesh of the PBEsol set: rta.in of the PBEsol set with
                  PREFIX/FCSXML of NAME and the &cell rebuilt from NAME's conventional cell by the same lattice
                  transformation (ms1to1.swap_cell); BORNINFO from the PBE Born charges (Born_PBE/<material>),
                  mapped onto anphon's primitive atoms by position (kappa.py borninfo). The scans (scan.py) then run
                  on these templates.
  disp            harmonic dispersions of PBEsol, PBE and the uMLIPs from the supercell FC2 (see disp)
  checkborn       validation: the same BORNINFO construction with the PBEsol cell and Born_PBEsol reproduces the
                  BORNINFO of the PBEsol GeO2 set
usage: python3 pbe_fc.py CMD [NAME]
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

ROOT = Path("/home/rdettori/Projects/ET_Coatings")
AN = ROOT / "Anharmonic"
sys.path.insert(0, str(AN)); sys.path.insert(0, str(ROOT / "Alamode_convergence"))
os.environ.setdefault("MLIP", "ms")
sys.path.insert(0, str(ROOT / "MatterSim_1to1"))
import fit_cubic as FC
import kappa as KP
from alamode_lib import write_alm_in
from ms1to1 import swap_cell

JOINT = {"GeO2_P42mnm_lf": range(30), "TiO2_I41amd_lfk": range(30), "Ta2O5_C2c_lf": range(150)}
MATERIAL = {"GeO2_P42mnm_lf": "GeO2_P42mnm", "TiO2_I41amd_lfk": "TiO2_I41amd", "Ta2O5_C2c_lf": "Ta2O5_C2c"}


def log(msg):
    with open(ROOT / "PBE_ref/progress.txt", "a") as fh:
        fh.write(f"[{__import__('time').strftime('%F %T')}] {os.uname().nodename}: {msg}\n")
    print(msg, flush=True)


def fit(name):
    base = name.rsplit("_", 1)[0]
    w = AN / name
    info = json.loads((w / "setup.json").read_text())
    s = read(w / "supercell.vasp"); kd, cut = info["kd"], info["cubic_cutoff"]
    res = {}
    d = w / "fit/harm"; d.mkdir(parents=True, exist_ok=True)
    res["harm_configs"] = FC.dfset(w, "harm", d / "DFSET")
    write_alm_in(d / "alm_opt.in", name, "optimize", s, kd, norder=1, dfset="DFSET")
    res["harm_fit_error_%"] = FC.fit_error(FC.alm(d, "alm_opt.in"))
    if any((w / "forces").glob("rand_*.npz")):
        d = w / "fit/cubic_ols"; d.mkdir(parents=True, exist_ok=True)
        res["random_configs"] = FC.dfset(w, "rand", d / "DFSET", JOINT[base])
        d = w / "fit/joint_ols"; d.mkdir(parents=True, exist_ok=True)
        (d / "DFSET").write_text((w / "fit/harm/DFSET").read_text() + (w / "fit/cubic_ols/DFSET").read_text())
        write_alm_in(d / "alm_opt.in", name, "optimize", s, kd, norder=2, cubic_cutoff_ang=cut, dfset="DFSET")
        res["joint_ols_fit_error_%"] = FC.fit_error(FC.alm(d, "alm_opt.in", threads=int(os.environ.get("OMP_NUM_THREADS", 16))))
    (w / "fit/summary.json").write_text(json.dumps(res, indent=1))
    log(f"fit {name}: {res}")


def born_text(rta_text, born_dir, workdir, prefix, fcsxml):
    """BORNINFO for the anphon cell of rta_text: dry anphon run (phonons at Gamma, no NAC) for the primitive atom list"""
    keep, cell, lat = KP.blocks(rta_text)
    d0 = workdir / "atoms"; d0.mkdir(parents=True, exist_ok=True)
    gen = [f"  PREFIX = {prefix}", "  MODE = phonons", f"  FCSXML = {fcsxml}"] + keep
    inp = "&general\n" + "\n".join(gen) + "\n/\n\n" + cell + "\n\n&kpoint\n  1\n  G 0 0 0 X 0.5 0 0 2\n/\n"
    (d0 / "dry.in").write_text(inp)
    return KP.borninfo(KP.run(d0, "dry.in", 1), lat, born_dir)[0]


def templates(name):
    base = name.rsplit("_", 1)[0]
    src, w = AN / base, AN / name
    cd, cm = read(src / "conventional.vasp").cell[:], read(w / "conventional.vasp").cell[:]
    fcs = w / "fit/joint_ols" / f"{name}.xml"
    assert fcs.exists(), f"{fcs} missing (run fit first)"
    btxt = None
    for qsrc in sorted(src.glob("kappa/q*x*x*")):
        if not (qsrc / "rta.in").exists():
            continue
        q = w / "kappa" / qsrc.name; q.mkdir(parents=True, exist_ok=True)
        t = (qsrc / "rta.in").read_text()
        assert "FC2XML" not in t, "template with FC2XML not handled"
        t = re.sub(r"PREFIX\s*=\s*\S+", f"PREFIX = {name}", t)
        t = re.sub(r"FCSXML\s*=\s*\S+", lambda _: f"FCSXML = {fcs}", t)
        t, _ = swap_cell(t, cd, cm)
        (q / "rta.in").write_text(t)
        if btxt is None:
            btxt = born_text(t, ROOT / "Born_PBE" / MATERIAL[base], w / "kappa", name, fcs)
        (q / "BORNINFO").write_text(btxt)
        log(f"templates {name}: {q.relative_to(AN)}")


DISP = {  # case: (PBEsol production set, conventional cell of the paper's bands.in template)
    "GeO2": ("GeO2_P42mnm_lf", lambda K: K.conventional_cell_and_path(read(ROOT / "QHA/GeO2_P42mnm_tight/v1.000/relax/CONTCAR"), 1e-3)[2]),
    "anatase": ("TiO2_I41amd_lfk", lambda K: read(AN / "TiO2_I41amd_lfk/conventional.vasp")),
    "Ta2O5": ("Ta2O5_C2c_lf", lambda K: K.conventional_cell_and_path(read(ROOT / "QHA/Ta2O5_C2c_tight/v1.000/relax/CONTCAR"), 1e-3)[2])}
DISP_SETS = [("PBEsol", "", "Born_PBEsol"), ("PBE", "_pbe", "Born_PBE"), ("MatterSim", "_ms", "Born_PBE"),
             ("MACE", "_mace", "Born_PBE"), ("SevenNet", "_7net", "Born_PBE"), ("Orb", "_orb", "Born_PBE")]


def disp():
    """Harmonic dispersions from the FC2 of the force-constant supercells (fit/harm of each set: same supercell,
    same 0.02 A patterns) along the paper's paths, with NAC. PBEsol with its own Born charges; PBE and every uMLIP
    with the PBE Born charges and eps_inf (BORNINFO built for the PBE cell, reused verbatim for the uMLIP cells:
    same atom order, as in the 1:1 study). Output PBE_ref/phon/<case>/<label>/, summary phon/summary.json."""
    sys.path.insert(0, str(ROOT / "Phonon_PBEsol_kconv"))
    _a = sys.argv; sys.argv = [sys.argv[0], "A"]
    import run_kconv as K
    sys.argv = _a
    out = {}
    for case, (base, tconv) in DISP.items():
        tmpl = (ROOT / "Paper/data/phon" / case / "bands.in").read_text()
        ct = tconv(K).cell[:]
        res, born = {}, {}
        for lab, suf, bdir in DISP_SETS:
            w = AN / f"{base}{suf}"
            xml = w / "fit/harm" / f"{base}{suf}.xml"
            if not xml.exists():
                continue
            d = ROOT / "PBE_ref/phon" / case / lab; d.mkdir(parents=True, exist_ok=True)
            t = re.sub(r"FCSXML\s*=\s*\S+", lambda _: f"FCSXML = {xml}", tmpl)
            t = re.sub(r"PREFIX\s*=\s*\S+", f"PREFIX = {case}", t)
            t, _ = swap_cell(t, ct, read(w / "conventional.vasp").cell[:])
            (d / "bands.in").write_text(t)
            if bdir not in born:
                if lab not in ("PBEsol", "PBE"):
                    continue                      # the PBE set (and its BORNINFO) is needed first
                born[bdir] = born_text(t, ROOT / bdir / MATERIAL[base], d, case, xml)
            (d / "BORNINFO").write_text(born[bdir])
            subprocess.run(["/home/rdettori/Softwares/alamode/_build/anphon/anphon", "bands.in"], cwd=d, check=True,
                           stdout=open(d / "bands.log", "w"), stderr=subprocess.STDOUT,
                           env={"OMP_NUM_THREADS": "8", "PATH": "/usr/bin:/bin"})
            res[lab] = np.loadtxt(d / f"{case}.bands")[:, 1:]
        s = {lab: dict(max=float(b.max()), min=float(b.min())) for lab, b in res.items()}
        for ref in ("PBE", "PBEsol"):
            if ref in res:
                for lab, b in res.items():
                    if lab != ref and b.shape == res[ref].shape:
                        s[lab][f"rms_vs_{ref}"] = float(np.sqrt(np.mean((b - res[ref]) ** 2)))
                        s[lab][f"max_rel_vs_{ref}"] = float(b.max() / res[ref].max() - 1)
        out[case] = s
        log(f"disp {case}: " + "; ".join(f"{lab} max {v['max']:.1f}" + (f" (rms vs PBE {v['rms_vs_PBE']:.1f})" if "rms_vs_PBE" in v else "")
                                         for lab, v in s.items()))
    (ROOT / "PBE_ref/phon/summary.json").write_text(json.dumps(out, indent=1))


def checkborn():
    src = AN / "GeO2_P42mnm_lf"; q = src / "kappa/q11x11x16"
    tmp = ROOT / "PBE_ref/checkborn"; tmp.mkdir(exist_ok=True)
    t = born_text((q / "rta.in").read_text(), ROOT / "Born_PBEsol/GeO2_P42mnm", tmp, "GeO2_P42mnm_lf",
                  src / "fit/joint_ols/GeO2_P42mnm_lf.xml")
    a = np.array(t.split(), float); b = np.array((q / "BORNINFO").read_text().split(), float)
    print(f"checkborn: max |new - stored| = {np.abs(a - b).max():.2e} over {len(a)} numbers")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "fit":
        fit(sys.argv[2])
    elif cmd == "templates":
        templates(sys.argv[2])
    elif cmd == "disp":
        disp()
    elif cmd == "checkborn":
        checkborn()
