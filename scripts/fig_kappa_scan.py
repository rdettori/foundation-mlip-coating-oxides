"""Fig. 4: lattice thermal conductivity at 300 K vs the cubic cutoff (RTA, NAC, Gamma acoustic modes
excluded), least squares (filled, solid) and elastic net (open, dashed). GeO2, anatase and Ta2O5: FC2
fixed to the production joint fit (scan.py FIXFC2=1). Quartz: all 300 configurations (150 at 0.04 A +
75 +/-u pairs at 0.06 A); anatase: all 90 (30 at 0.04 A + 30 pairs); the earlier sets without pairs in grey.
Fig. A3: quartz, anatase and Ta2O5 kappa vs the number of random configurations (least squares).
Reference values are drawn as short grey segments at the right edge of each panel."""
import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from style import C, LABEL, INK, INK2, GRID, COL2, panel_label, save

A = Path(__file__).resolve().parents[1] / "data/Anharmonic"


def rows(name, f):
    p = A / name / f
    return json.loads(p.read_text()) if p.exists() else []


def series(rs, method, comp):
    r = sorted((x for x in rs if x["method"] == method), key=lambda x: x["cutoff"])
    return np.array([x["cutoff"] for x in r]), np.array([x["kappa300_diag"][comp] for x in r])


# per material: dataset rows, components (index, marker, label), reference values (value, label)
PANELS = [
    ("quartz", rows("SiO2_quartz_lf", "scan_q10x10x9_r0-300.json"),
     [(0, "o", r"$\perp c$"), (2, "^", r"$\parallel c$")], [(6.2, "exp."), (10.4, "exp.")], (0, 15)),
    ("GeO2", rows("GeO2_P42mnm_lf", "scan_q11x11x16_ffc2.json"),
     [(0, "o", r"$\perp c$"), (2, "^", r"$\parallel c$")], [(51.0, "exp., polycryst.")], (25, 60)),
    ("anatase", rows("TiO2_I41amd_lfk", "scan_q9x9x9_r0-90_ffc2.json"),
     [(0, "o", r"$\perp c$"), (2, "^", r"$\parallel c$")], [(5.0, "exp.")], (0, 10)),
    # Ta2O5 frame: x || b (unique axis), y || a, z || c*; Togo (phono3py, PBEsol) mapped to this frame
    ("Ta2O5", rows("Ta2O5_C2c_lf", "scan_q7x7x9_ffc2.json"),
     [(0, "s", r"$\parallel b$"), (1, "o", r"$\parallel a$"), (2, "^", r"$\parallel c^*$")],
     [(6.08, "calc."), (4.76, "calc."), (6.96, "calc.")], (3, 9)),
]

OLD = {"quartz": ("SiO2_quartz_lf", "scan_q10x10x9.json"), "anatase": ("TiO2_I41amd_lfk", "scan_q9x9x9_ffc2.json")}

fig, axs = plt.subplots(1, 4, figsize=(COL2, 2.15), gridspec_kw=dict(wspace=0.42))
for k, (ax, (case, rs, comps, refs, ylim)) in enumerate(zip(axs, PANELS)):
    col = C[case]
    if case in OLD:  # earlier sets without pairs (quartz 150, anatase 30 configurations at 0.04 A), least squares
        old = rows(*OLD[case])
        for comp, mk, _ in comps:
            x, y = series(old, "ols", comp)
            ax.plot(x, y, color=GRID, lw=1.0, marker=mk, ms=3.2, mfc=GRID, mec=GRID, zorder=1)
    xmax = 0
    for comp, mk, lab in comps:
        for method, ls, filled in (("ols", "-", True), ("enet", (0, (3, 1.6)), False)):
            x, y = series(rs, method, comp)
            if not len(x):
                continue
            xmax = max(xmax, x.max())
            ax.plot(x, y, color=col, ls=ls, lw=1.1, marker=mk, ms=4.0,
                    mfc=col if filled else "white", mec=col, mew=0.9, zorder=3)
        x, y = series(rs, "ols", comp)
        ax.annotate(lab, (x[-1], y[-1]), xytext=(4, 0),
                    textcoords="offset points", fontsize=6.5, color=INK, va="center", ha="left")
    lo, hi = (3.3, 6.8) if case == "quartz" else (3.8, 6.1 if case != "Ta2O5" else 5.55)
    for v, lab in refs:  # reference values: short grey bars across the right spine (explained in the caption)
        ax.plot([hi - 0.05 * (hi - lo), hi + 0.05 * (hi - lo)], [v, v], color=INK2, lw=1.6,
                solid_capstyle="butt", clip_on=False, zorder=4)
    ax.set_xlim(lo, hi); ax.set_ylim(*ylim)
    ax.set_xlabel(r"Cubic cutoff ($\mathrm{\AA}$)")
    if k == 0:
        ax.set_ylabel(r"$\kappa$ (W m$^{-1}$K$^{-1}$)")
    ax.set_title(LABEL[case], fontsize=7.5, color=INK, pad=3)
    panel_label(ax, "abcd"[k], x=0.04, y=0.96)

handles = [Line2D([], [], color=INK2, ls="-", marker="o", ms=3.6, mfc=INK2, mec=INK2, lw=1.1, label="least squares"),
           Line2D([], [], color=INK2, ls=(0, (3, 1.6)), marker="o", ms=3.6, mfc="white", mec=INK2, lw=1.1, label="elastic net"),
           Line2D([], [], color=GRID, ls="-", marker="o", ms=3.2, mfc=GRID, mec=GRID, lw=1.0,
                  label=r"earlier sets without $\pm u$ pairs (least squares)")]
fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=3, fontsize=6.5, handlelength=2.6,
           columnspacing=1.6)
save(fig, "figS_kappa_cutoff")

# ---------------- Fig. A3: data size ----------------
Q = {  # label: (file, marker, number offset)
    "old": ("150 at 0.04 Å", "o"), "pairs": (r"$\pm u$ pairs at 0.06 Å", "s"), "all": ("all 300", "D")}


def size_points(name, files, cut, comp, method="ols"):
    pts = []
    for f, n in files:
        for r in rows(name, f):
            if r["method"] == method and abs(r["cutoff"] - cut) < 1e-6:
                pts.append((n, r["kappa300_diag"][comp]))
    return np.array(sorted(pts))


old_files = [("scan_q10x10x9_r0-75.json", 75), ("scan_q10x10x9_r0-100.json", 100), ("scan_q10x10x9.json", 150)]
pair_files = [("scan_q10x10x9_r150-250.json", 100), ("scan_q10x10x9_r150-300.json", 150)]
all_files = [("scan_q10x10x9_r0-300.json", 300)]
ta_files = [("scan_q7x7x9_r0-75_ffc2.json", 75), ("scan_q7x7x9_r0-100_ffc2.json", 100), ("scan_q7x7x9_ffc2.json", 150)]

# anatase (Nov 19): first 30 at 0.04 A, 30 +/-u pairs at 0.06 A (rand_030..089), FC2 fixed
an_old = [("scan_q9x9x9_ffc2.json", 30)]
an_pairs = [("scan_q9x9x9_r30-70_ffc2.json", 40), ("scan_q9x9x9_r30-90_ffc2.json", 60)]
an_all = [("scan_q9x9x9_r0-70_ffc2.json", 70), ("scan_q9x9x9_r0-90_ffc2.json", 90)]

fig, axs = plt.subplots(1, 4, figsize=(COL2, 2.15), gridspec_kw=dict(wspace=0.38))
for k, (comp, title) in enumerate(((0, r"$\alpha$-SiO$_2$, $\perp c$"), (2, r"$\alpha$-SiO$_2$, $\parallel c$"))):
    ax = axs[k]
    for files, mk in ((old_files, "o"), (pair_files, "s"), (all_files, "D")):
        for cut, ls, filled in ((5.0, "-", True), (6.0, (0, (3, 1.6)), False)):
            p = size_points("SiO2_quartz_lf", files, cut, comp)
            if not len(p):
                continue
            ax.plot(p[:, 0], p[:, 1], color=C["quartz"], ls=ls, lw=1.1, marker=mk, ms=3.8,
                    mfc=C["quartz"] if filled else "white", mec=C["quartz"], mew=0.9)
    ax.axhline(6.2 if comp == 0 else 10.4, color=INK2, lw=0.8, ls=(0, (1, 1.5)))
    ax.text(66, (6.2 if comp == 0 else 10.4), "exp.", fontsize=5.5, color=INK2, ha="left", va="bottom")
    ax.set_xlim(60, 320); ax.set_ylim(0, 8 if comp == 0 else 15)
    ax.set_xlabel("Random configurations"); ax.set_title(title, fontsize=7.5, pad=3)
    if k == 0:
        ax.set_ylabel(r"$\kappa$ (W m$^{-1}$K$^{-1}$)")
    panel_label(ax, "ab"[k], x=0.04, y=0.96)
ax = axs[2]
for comp, lab in ((0, r"$\perp c$"), (2, r"$\parallel c$")):
    for files, mk in ((an_old, "o"), (an_pairs, "s"), (an_all, "D")):
        for cut, ls, filled in ((5.0, "-", True), (5.5, (0, (3, 1.6)), False)):
            p = size_points("TiO2_I41amd_lfk", files, cut, comp)
            if not len(p):
                continue
            ax.plot(p[:, 0], p[:, 1], color=C["anatase"], ls=ls, lw=1.1, marker=mk, ms=3.8,
                    mfc=C["anatase"] if filled else "white", mec=C["anatase"], mew=0.9)
    p = size_points("TiO2_I41amd_lfk", an_all, 5.0, comp)
    ax.annotate(lab, (p[-1, 0], p[-1, 1]), xytext=(4, 0), textcoords="offset points", fontsize=6.5, va="center")
ax.set_xlim(20, 114); ax.set_ylim(0, 10); ax.set_xlabel("Random configurations")
ax.set_title(LABEL["anatase"], fontsize=7.5, pad=3)
panel_label(ax, "c", x=0.04, y=0.96)
ax = axs[3]
for comp, lab in ((0, r"$\parallel b$"), (1, r"$\parallel a$"), (2, r"$\parallel c^*$")):
    for cut, ls, filled in ((4.5, "-", True), (5.0, (0, (3, 1.6)), False)):
        p = size_points("Ta2O5_C2c_lf", ta_files, cut, comp)
        if not len(p):
            continue
        ax.plot(p[:, 0], p[:, 1], color=C["Ta2O5"], ls=ls, lw=1.1, marker="o", ms=3.8,
                mfc=C["Ta2O5"] if filled else "white", mec=C["Ta2O5"], mew=0.9)
    p = size_points("Ta2O5_C2c_lf", ta_files, 4.5, comp)
    ax.annotate(lab, (p[-1, 0], p[-1, 1]), xytext=(4, 0), textcoords="offset points", fontsize=6.5, va="center")
ax.set_xlim(60, 184); ax.set_ylim(3, 9); ax.set_xlabel("Random configurations")
ax.set_title(LABEL["Ta2O5"], fontsize=7.5, pad=3)
panel_label(ax, "d", x=0.04, y=0.96)
mk = [Line2D([], [], color=INK2, marker=m, ls="none", ms=3.8, label=l) for m, l in
      (("o", r"0.04 $\mathrm{\AA}$ random set (subsets)"), ("s", r"$\pm u$ pairs at 0.06 $\mathrm{\AA}$ (subsets)"),
       ("D", r"all configurations (SiO$_2$, TiO$_2$)"))]
ln = [Line2D([], [], color=INK2, ls="-", lw=1.1,
             label=r"SiO$_2$ 5, TiO$_2$ 5, Ta$_2$O$_5$ 4.5 $\mathrm{\AA}$"),
      Line2D([], [], color=INK2, ls=(0, (3, 1.6)), lw=1.1,
             label=r"SiO$_2$ 6, TiO$_2$ 5.5, Ta$_2$O$_5$ 5 $\mathrm{\AA}$")]
handles = [mk[0], ln[0], mk[1], ln[1], mk[2]]   # legend fills column-wise: row 1 markers, row 2 lines
fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=3, fontsize=6.2, handlelength=2.4,
           columnspacing=1.2)
save(fig, "figS_kappa_datasize")
