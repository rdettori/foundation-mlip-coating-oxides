"""Fig. 3: numerical precision required by anharmonic observables.
(a) alpha-quartz alpha_V(T) with LREAL = Auto vs .FALSE. (same structures, same protocol);
(b) force differences relative to the force signal: LREAL Auto vs .FALSE., and Gamma-only vs
    k-mesh, on identical displaced supercells (random configurations, harmonic patterns as dots);
(c) anatase zone-centre frequencies vs electronic k-sampling (12-atom cell, IBRION=6), as
    deviations from the 8x8x4 reference; an MxMxN mesh equals Gamma-only in an MxMxN supercell."""
import re
import json
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from ase.io import read
from style import C, LABEL, INK, INK2, GRID, ORDER, COL2, panel_label, save

R = Path(__file__).resolve().parents[1] / "data"
# --- (b) data: compare_lreal.py / compare_kcheck.py output (Nov 8), % of rms force signal
LREAL = {"quartz": (0.42, 0.64), "GeO2": (0.69, 0.74), "anatase": (1.00, 1.48), "Ta2O5": (0.57, 0.83)}  # (rand, harm)
KMESH = {"GeO2": (0.30, 0.28), "anatase": (2.49, 2.81), "Ta2O5": (0.19, 0.16)}


def gamma_modes(outcar, poscar):
    P = read(poscar); frac = P.get_scaled_positions(); nat = len(P)
    partner = []
    for i in range(nat):
        d = frac - (frac[i] + 0.5) % 1.0; d -= np.round(d)
        partner.append(int(np.argmin(np.linalg.norm(d @ P.cell.array, axis=1))))
    t = Path(outcar).read_text()
    blk = t[t.rfind("Eigenvectors and eigenvalues of the dynamical matrix"):]
    blk = blk[:blk.find("Eigenvectors after division by SQRT(mass)")] if "Eigenvectors after division" in blk else blk
    heads = re.findall(r"\d+ (f  =|f/i=)\s+\S+ THz\s+\S+ 2PiTHz\s+(\S+) cm-1", blk)
    bodies = re.split(r"\n\s*\d+ f(?:  =|/i=)", blk)[1:]
    out = []
    for (fl, w), body in zip(heads, bodies):
        rows = re.findall(r"^\s*(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s*$", body, re.M)[:nat]
        e = np.array([[float(x) for x in r[3:]] for r in rows])
        out.append(((-1 if "i" in fl else 1) * float(w), np.sum(e * e[partner]) / np.sum(e * e)))
    return sorted(out)


fig, axs = plt.subplots(1, 3, figsize=(COL2, 2.1), gridspec_kw=dict(wspace=0.38, width_ratios=[1, 1.15, 1.1]))
# (a)
ax = axs[0]
for fn, ls, lab in (("qha_result_lreal_auto.json", (0, (3, 1.5)), "LREAL = Auto"), ("qha_result.json", "-", "LREAL = .FALSE.")):
    r = json.loads((R / "QHA/SiO2_quartz_tight" / fn).read_text())
    T, a, ok = np.array(r["T"]), np.array(r["alpha_V"]) * 1e6, np.array(r["inside_sampled_range"])
    m = ok & (T <= 600)
    if not ok.all():
        m &= T < T[np.argmin(ok)] - 10      # drop the last valid point (one-sided gradient at the range edge)
    ax.plot(T[m], a[m], color=C["quartz"], ls=ls, lw=1.3, label=lab)
ax.set_xlim(0, 600); ax.set_ylim(0, 100); ax.set_xlabel("$T$ (K)"); ax.set_ylabel(r"$\alpha_V$ (10$^{-6}$ K$^{-1}$)")
ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.62), fontsize=6.5, handlelength=2.2)
ax.text(0.97, 0.05, LABEL["quartz"] + ", PBE+D3", transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5, color=INK2)
# (b)
ax = axs[1]; w = 0.36
for k, case in enumerate(ORDER):
    for j, (src, hatch, fc) in enumerate(((LREAL, None, C[case]), (KMESH, "//////", "white"))):
        if case not in src:
            ax.text(k + (j - 0.5) * w, 0.04, "n/a", ha="center", va="bottom", fontsize=5.5, color=INK2, rotation=90)
            continue
        rnd, hm = src[case]
        ax.bar(k + (j - 0.5) * w, rnd, width=w * 0.9, color=fc, edgecolor=C[case], hatch=hatch, lw=0.8)
        ax.plot(k + (j - 0.5) * w, hm, "o", ms=2.6, color=INK, zorder=3)
ax.set_xticks(range(4)); ax.set_xticklabels(["SiO$_2$", "GeO$_2$", "TiO$_2$", "Ta$_2$O$_5$"], fontsize=6.5)
ax.tick_params(axis="x", length=0, top=False); ax.set_ylim(0, 3.2); ax.set_xlim(-0.6, 3.6)
ax.set_ylabel(r"rms $\Delta F$ / rms $F$ (%)")
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
ax.legend(handles=[Patch(facecolor="0.6", edgecolor="0.4", label="Auto vs .FALSE."),
                   Patch(facecolor="white", edgecolor="0.4", hatch="//////", label=r"$\Gamma$ vs $k$-mesh"),
                   Line2D([], [], marker="o", ls="", ms=2.6, color=INK, label="harmonic patterns")],
          loc="upper left", bbox_to_anchor=(0.0, 0.9), fontsize=6, handlelength=1.4)
# (c)
ax = axs[2]
K = R / "Anharmonic/kcheck_unitcell/TiO2_I41amd"
ref = gamma_modes(K / "mesh_8x8x4/OUTCAR", K / "POSCAR")
mk = {"3x3x2": ("v", INK2), "4x4x2": ("o", C["anatase"]), "6x6x2": ("s", INK)}
for m, (sym, col) in mk.items():
    md = gamma_modes(K / f"mesh_{m}/OUTCAR", K / "POSCAR")
    w0 = np.array([x[0] for x in ref]); w1 = np.array([x[0] for x in md])
    g = np.array([x[1] for x in ref]) > 0.5           # true Gamma modes of the primitive cell
    sel = (w0 > 20)
    ax.plot(w0[sel & g], (w1 - w0)[sel & g], sym, ms=3.2, mfc=col if m != "3x3x2" else "white", mec=col, mew=0.7,
            ls="", label=m.replace("x", r"$\times$"))
    ax.plot(w0[sel & ~g], (w1 - w0)[sel & ~g], sym, ms=3.2, mfc="none", mec=col, mew=0.5, alpha=0.6, ls="")
ax.axhline(0, color=INK2, lw=0.5)
ax.set_xlabel(r"$\omega$ (8$\times$8$\times$4) (cm$^{-1}$)"); ax.set_ylabel(r"$\omega(k) - \omega$(8$\times$8$\times$4) (cm$^{-1}$)")
ax.set_xlim(0, 680); ax.set_ylim(-45, 35)
ax.legend(loc="lower right", fontsize=6, handlelength=1.0, title=r"$k$-mesh (a-TiO$_2$)", title_fontsize=6)
for k, ax in enumerate(axs):
    panel_label(ax, "abc"[k], x=0.04, y=0.96)
save(fig, "figS_numerics")
