"""Volume-only quasi-harmonic analysis of the run_qha.py data.

F(V,T) = E0(V) + F_vib(V,T) per formula unit (F_vib from anphon .thermo, zero-point
included), fitted at each T with a least-squares cubic polynomial in V -> V(T), B(T).
alpha_V = dlnV/dT. Lattice parameters follow the static fixed-volume relaxed shapes
(conventional cell), interpolated to V(T) -> approximate linear expansion
coefficients (shape not free-energy optimised: a known limitation of 1D QHA).
Temperatures at which V(T) leaves the sampled volume range are flagged and cut.

Dec 11 (user decision): F_vib excludes the Gamma acoustic modes, which anphon's .thermo keeps whenever their
numerical frequency is above 1e-8 Ry (gamma_fix.py, QHA/diag_gamma/README.md). QHA_GAMMA_FIX=0 restores the old
behaviour. Ta2O5 now uses this plain cubic fit like the other oxides (qha_split_fit.py is kept as a check).

Usage: python3 analyze_qha.py [NAME ...]  -> QHA/<NAME>/qha_result.json, qha_<NAME>.png
"""
import os
os.environ["MPLBACKEND"] = "Agg"
import re
import sys
import json
import warnings
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from ase.io import read

ROOT = Path("/home/rdettori/Projects/ET_Coatings")
sys.path.insert(0, str(ROOT / "Phonon_PBEsol_kconv"))
warnings.filterwarnings("ignore")
import run_kconv as K
from run_qha import STRUCTURES, SYMPREC, LREAL_FALSE
import gamma_fix

HERE = Path(__file__).parent
RY = 13.605693122994
EV_A3_TO_GPA = 160.21766208
ATOMS_PER_FU = {"SiO2": 3, "GeO2": 3, "TiO2": 3, "Ta2O5": 7}
GAMMA_FIX = os.environ.get("QHA_GAMMA_FIX", "1") != "0"


def load(name):
    pts = []
    for s in STRUCTURES[name][4]:
        w = HERE / name / f"v{s:.3f}"
        # LREAL = .FALSE. sets: only their own phonons (never mixed with LREAL = Auto volumes)
        lf = name in LREAL_FALSE
        if not (w / ("DONE_lf" if lf else "DONE")).exists():
            continue
        rj = json.loads((w / "relax" / "relax.json").read_text())
        apf = ATOMS_PER_FU[name.split("_")[0]]
        nfu_cell = rj["nat"] / apf
        # +/- displacement data (run_qha.py pm) where available, else the one-sided set
        th_dir = next(d for d in (w / ph / name / "gamma_k111" / "thermo"
                                  for ph in (("phonon_lf",) if lf else ("phonon_pm", "phonon")))
                      if (d / f"{name}.thermo").exists())
        log = (th_dir / "anphon.log").read_text()
        blk = re.search(r"Atomic positions in the primitive cell \(fractional\):\s*\n(.*?)\n\s*\n", log, re.S).group(1)
        nfu_prim = len(blk.strip().splitlines()) / apf
        th = np.loadtxt(th_dir / f"{name}.thermo")
        F = th[:, 4] * RY / nfu_prim
        if GAMMA_FIX:
            F = F - gamma_fix.correction_eV(th_dir, th[:, 0], nfu_prim)
        _, _, conv = K.conventional_cell_and_path(read(w / "relax" / "CONTCAR"), SYMPREC)
        pts.append(dict(s=s, V=rj["V_A3"] / nfu_cell, E0=rj["E0_eV"] / nfu_cell, P=rj["pressure_kB"],
                        T=th[:, 0], F=F, conv=conv.cell.cellpar()))
    return sorted(pts, key=lambda p: p["V"])


def analyze(name):
    pts = load(name)
    if len(pts) < 4:
        print(f"{name}: only {len(pts)} volumes done, skipped")
        return None
    V = np.array([p["V"] for p in pts]); T = pts[0]["T"]
    F = np.array([p["E0"] + p["F"] for p in pts])           # (nV, nT)
    cp = np.array([p["conv"] for p in pts])                 # (nV, 6)
    res = dict(T=[], V=[], B=[], inside=[])
    # least-squares cubic polynomial in V at each T (smooths phonon noise; quartz soft
    # modes are noise-limited at 1% volume steps); minimum searched inside the sampled range
    res["fit_rms_meV"] = []
    for it, t in enumerate(T):
        c = np.polyfit(V, F[:, it], 3)
        res["fit_rms_meV"].append(float(1000 * np.sqrt(np.mean((np.polyval(c, V) - F[:, it]) ** 2))))
        # analytic minimum (dF/dV = 0, d2F/dV2 > 0): a grid search quantised V(T) and hence alpha_V
        r = np.roots(np.polyder(c))
        r = r[np.isreal(r)].real
        r = r[(np.polyval(np.polyder(c, 2), r) > 0) & (r >= V.min()) & (r <= V.max())]
        inside = len(r) > 0
        v0 = r[0] if inside else min((V.min(), V.max()), key=lambda v: np.polyval(c, v))
        b = v0 * np.polyval(np.polyder(c, 2), v0)
        res["T"].append(float(t)); res["V"].append(float(v0)); res["B"].append(float(b * EV_A3_TO_GPA))
        res["inside"].append(bool(inside))
    Tn, Vt = np.array(res["T"]), np.array(res["V"])
    ok = np.array(res["inside"])
    alpha_V = np.gradient(np.log(Vt), Tn)
    # lattice parameters: quadratic interpolation of the relaxed conventional shapes vs V
    lat = {}
    for k, lab in enumerate("a b c alpha beta gamma".split()):
        coef = np.polyfit(V, cp[:, k], 2)
        x = np.polyval(coef, Vt)
        lat[lab] = x.tolist()
        if k < 3:
            lat[f"alpha_{lab}"] = np.gradient(np.log(x), Tn).tolist()
    out = dict(name=name, functional=STRUCTURES[name][1], volumes_per_fu=V.tolist(),
               static_E0_per_fu=[p["E0"] for p in pts], residual_pressure_kB=[p["P"] for p in pts],
               fit_rms_meV=res["fit_rms_meV"], T=res["T"], V_per_fu=res["V"], B_GPa=res["B"], inside_sampled_range=res["inside"],
               alpha_V=alpha_V.tolist(), lattice=lat)
    (HERE / name / "qha_result.json").write_text(json.dumps(out, indent=1))
    t_max = Tn[ok].max() if ok.any() else 0
    i300 = int(np.argmin(np.abs(Tn - 300)))
    print(f"{name:12s} ({len(pts)} volumes): V(0 K)={Vt[0]:.3f}, V(300 K)={Vt[i300]:.3f} A^3/f.u., "
          f"B(300 K)={res['B'][i300]:.0f} GPa, alpha_V(300 K)={alpha_V[i300] * 1e6:.1f}e-6/K, "
          f"linear(300 K) a/b/c = {lat['alpha_a'][i300] * 1e6:.1f}/{lat['alpha_b'][i300] * 1e6:.1f}/"
          f"{lat['alpha_c'][i300] * 1e6:.1f} e-6/K; valid (inside sampled V) up to {t_max:.0f} K; "
          f"fit rms {np.mean(res['fit_rms_meV']):.3f} meV/f.u.")

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].plot(Tn[ok], Vt[ok], "-"); ax[0].set_xlabel("T (K)"); ax[0].set_ylabel("V (Å$^3$/f.u.)")
    ax[1].plot(Tn[ok], alpha_V[ok] * 1e6, label="volumetric")
    for lab in "abc":
        ax[1].plot(Tn[ok], np.array(lat[f"alpha_{lab}"])[ok] * 1e6, "--", label=lab)
    ax[1].set_xlabel("T (K)"); ax[1].set_ylabel("α (10$^{-6}$ K$^{-1}$)"); ax[1].legend()
    for it in range(0, len(Tn), max(1, len(Tn) // 6)):
        ax[2].plot(V, F[:, it] - F[:, it].min(), "o-", ms=3, label=f"{Tn[it]:.0f} K")
    ax[2].set_xlabel("V (Å$^3$/f.u.)"); ax[2].set_ylabel("F - min (eV/f.u.)"); ax[2].legend(fontsize=7)
    fig.suptitle(f"{name} ({STRUCTURES[name][1]}), volume-only QHA"); fig.tight_layout()
    fig.savefig(HERE / f"qha_{name}.png", dpi=110)
    return out


if __name__ == "__main__":
    for n in (sys.argv[1:] or STRUCTURES):
        analyze(n)
