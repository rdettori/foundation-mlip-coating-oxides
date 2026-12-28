"""Figures of the multi-model comparison (Paper_MatterSim/figures; Dec 11 revision, the MatterSim-only version is
figs_ms_draft.py). Colour = method: references in black (reference functional) and grey (PBE), the four uMLIPs in
the first four slots of the default categorical palette, each with its own line style or marker as well.
usage: python3 figs.py [dispersions|qha|kappa|coherent|kappaT|cumulative|all]"""
import sys
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "data"     # repository layout: data/ mirrors the original tree
REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "figures"
sys.path.insert(0, str(REPO / "scripts"))
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from style import LABEL, INK, INK2, GRID, COL2, ORDER, panel_label
from bands_util import load_bands

METHODS = ["ref", "pbe", "ms", "mace", "7net", "orb"]
MCOL = {"ref": "#111111", "pbe": "#8c8c8c", "ms": "#257de0", "mace": "#f47230", "7net": "#00b894", "orb": "#f2a600"}
MLS = {"ref": "-", "pbe": (0, (4, 1.6)), "ms": "-", "mace": (0, (5, 1.2, 1.2, 1.2)), "7net": (0, (1.4, 1.1)), "orb": (0, (3, 1.2))}
MMK = {"ref": "s", "pbe": "D", "ms": "o", "mace": "^", "7net": "v", "orb": "P"}
MLAB = {"pbe": "PBE", "ms": "MatterSim", "mace": "MACE", "7net": "SevenNet", "orb": "Orb"}
TAG = {"ms": "MatterSim", "mace": "MACE", "7net": "SevenNet", "orb": "Orb"}


def reflab(case):
    return "PBE+D3" if case == "quartz" else "PBEsol"


def jl(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf"); fig.savefig(OUT / f"{name}.png", dpi=200)
    plt.close(fig)


def legend_handles(kind="line", with_pbe=True):
    h = []
    for k in METHODS:
        if k == "pbe" and not with_pbe:
            continue
        lab = "reference (PBEsol; quartz PBE+D3)" if k == "ref" else MLAB[k]
        if kind == "line":
            h.append(Line2D([], [], color=MCOL[k], ls=MLS[k], lw=1.2, label=lab))
        else:
            h.append(Patch(facecolor=MCOL[k], edgecolor="white", lw=0.4, label=lab))
    return h


# ---------------------------------------------------------------- dispersions
def band_files(case):
    if case == "quartz":
        return {"ref": ROOT / "Paper/data/phon/quartz/quartz.bands", "ms": ROOT / "MatterSim_1to1/phon/quartz/quartz.bands",
                **{k: ROOT / f"MLIP_1to1/{k}/phon/quartz/quartz.bands" for k in ("mace", "7net", "orb")}}
    P = ROOT / "PBE_ref/phon" / case
    return {"ref": P / "PBEsol" / f"{case}.bands", "pbe": P / "PBE" / f"{case}.bands",
            **{k: P / TAG[k] / f"{case}.bands" for k in ("ms", "mace", "7net", "orb")}}


def fig_dispersions():
    fig, axs = plt.subplots(1, 4, figsize=(COL2, 2.5), gridspec_kw=dict(wspace=0.28))
    for n, (ax, case) in enumerate(zip(axs, ORDER)):
        files = band_files(case)
        segs, tl, tp, xr = load_bands(files["ref"])
        nrow = [len(s[0]) for s in segs]
        ymax = 0
        for k in ["ref", "pbe", "ms", "mace", "7net", "orb"]:
            if k not in files or not files[k].exists():
                continue
            w = np.loadtxt(files[k])[:, 1:]
            assert w.shape[0] == sum(nrow), (case, k)
            ymax = max(ymax, w.max())
            i0 = 0
            for (xs, _), nr in zip(segs, nrow):
                ax.plot(xs, w[i0:i0 + nr], color=MCOL[k], ls=MLS[k] if k in ("ref", "pbe") else "-",
                        lw=0.9 if k in ("ref", "pbe") else 0.55, zorder=3 if k in ("ref", "pbe") else 2)
                i0 += nr
        for p in tp:
            ax.axvline(p, color=GRID, lw=0.5, zorder=0)
        ax.set_xticks(tp); ax.set_xticklabels(tl, fontsize=5.2); ax.tick_params(axis="x", length=0, top=False)
        ax.set_xlim(*xr); ax.set_ylim(0, ymax * 1.03)
        ax.set_title(f"({'abcd'[n]}) " + LABEL[case], fontsize=7.5, pad=3)
    axs[0].set_ylabel(r"Frequency (cm$^{-1}$)")
    h = [Line2D([], [], color=MCOL[k], ls=MLS[k] if k in ("ref", "pbe") else "-", lw=1.2,
                label="reference (PBEsol; quartz PBE+D3)" if k == "ref" else MLAB[k]) for k in METHODS]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=6, fontsize=6.3, handlelength=2.4)
    save(fig, "fig2_dispersions")


LW = ROOT / "Anharmonic/coherent/linewidth_path"


def load_linewidths(case):
    """Path, frequencies and linewidths (full width 2 Gamma, cm^-1) of the reference from MODE = selfenergy
    (Anharmonic/coherent/linewidth_path/run_lw_path.py). Returns segments [(x, w[nk, nb], lw[nk, nb, nT])], tick
    labels and positions, temperatures."""
    import glob
    import h5py
    inp = (LW / case / "selfenergy.in").read_text()
    lines = inp.split("&kpoint")[1].split("/")[0].strip().splitlines()[1:]
    segdef = [l.split() for l in lines if l.strip()]
    # one run for the whole path, or one run per segment in segNN/ (launch_segments.py), concatenated in path order
    f = glob.glob(str(LW / case / "*.selfenergy.h5"))
    if not f:
        f = [glob.glob(str(LW / case / f"seg{s + 1:02d}" / "*.selfenergy.h5")) for s in range(len(segdef))]
        if not all(f):
            return None
        f = [g[0] for g in f]
    xk, br, fr, lw = [], [], [], []
    for fn in f:
        with h5py.File(fn, "r") as h:
            T = h["metadata/temperatures"][()]
            keys = sorted(h["targets"])
            xk += [h["targets"][k]["xk"][()] for k in keys]
            br += [int(h["targets"][k]["branch"][()]) for k in keys]
            fr += [float(h["targets"][k]["frequency"][()]) for k in keys]
            lw += [h["targets"][k]["linewidth"][()] for k in keys]
    xk, br, fr, lw = np.array(xk), np.array(br), np.array(fr), np.array(lw)
    nb = br.max() + 1 if br.min() == 0 else br.max()
    nk = len(br) // nb
    assert nk * nb == len(br)
    xk, fr, lw = xk.reshape(nk, nb, 3)[:, 0], fr.reshape(nk, nb), lw.reshape(nk, nb, -1)
    # single eigenvectors of a degenerate pair can get different widths; only the average is meaningful
    for i in range(nk):
        j = 0
        while j < nb:
            m = j + 1
            while m < nb and abs(fr[i, m] - fr[i, j]) < 1e-2:
                m += 1
            lw[i, j:m] = lw[i, j:m].mean(axis=0)
            j = m
    npts = int(segdef[0][-1])
    # path coordinate from the reciprocal cell of the &cell field (2 pi / a units are irrelevant for the plot)
    cell = np.array([[float(x) for x in l.split()] for l in inp.split("&cell")[1].split("/")[0].strip().splitlines()[1:4]])
    rec = np.linalg.inv(cell).T
    from bands_util import pretty
    dks = [np.linalg.norm(np.diff(xk[s * npts:(s + 1) * npts] @ rec, axis=0), axis=1) for s in range(len(segdef))]
    gap = 0.025 * sum(d.sum() for d in dks)  # visual gap at a path discontinuity, as in fig_phonons.load_bands
    segs, ticks, labs, x0 = [], [], [], 0.0
    for s, sd in enumerate(segdef):
        i0, i1 = s * npts, (s + 1) * npts
        a, b = sd[0], sd[4]
        if s == 0:
            ticks.append(x0); labs.append(pretty(a))
        elif segdef[s - 1][4] != a:          # discontinuity: gap, one tick "B|C" in the middle of it
            ticks[-1] += gap / 2; labs[-1] = labs[-1] + "|" + pretty(a); x0 += gap
        x = x0 + np.concatenate([[0.0], np.cumsum(dks[s])])
        segs.append((x, fr[i0:i1], lw[i0:i1]))
        ticks.append(x[-1]); labs.append(pretty(b))
        x0 = x[-1]
    return segs, labs, ticks, T


def fig_linewidth():
    """Dec 23 (user): reference dispersion with a band of half-width Gamma (total width = linewidth 2 Gamma) around
    each mode, at 300 K (dark) and 1000 K (light), placed with the coherent-conductivity discussion."""
    import sys as _s
    _s.path.insert(0, str(REPO / "scripts"))
    from bands_util import pretty
    fig, axs = plt.subplots(1, 4, figsize=(COL2, 2.6), gridspec_kw=dict(wspace=0.28, width_ratios=[1, 1, 1, 1.25]))
    out = {}
    for n, (ax, case) in enumerate(zip(axs, ORDER)):
        res = load_linewidths(case)
        if res is None:
            ax.set_title(f"({'abcd'[n]}) " + LABEL[case], fontsize=7.5, pad=3)
            continue
        segs, labs, ticks, T = res
        i300, i1000 = int(np.argmin(abs(T - 300))), int(np.argmin(abs(T - 1000)))
        ymax = 0
        for x, w, l in segs:
            for j in range(w.shape[1]):
                g1000, g300 = l[:, j, i1000] / 2, l[:, j, i300] / 2
                ax.fill_between(x, w[:, j] - g1000, w[:, j] + g1000, color="#9a9a9a", alpha=0.28, lw=0)
                ax.fill_between(x, w[:, j] - g300, w[:, j] + g300, color="#3c3c3c", alpha=0.45, lw=0)
                ax.plot(x, w[:, j], color=INK, lw=0.45)
            ymax = max(ymax, w.max())
        for p in ticks:
            ax.axvline(p, color=GRID, lw=0.4, zorder=0)
        ax.set_xticks(ticks); ax.set_xticklabels(labs, fontsize=4.6 if case == "Ta2O5" else 5.4)
        ax.tick_params(axis="x", length=0, top=False, pad=1.5); ax.tick_params(axis="y", labelsize=6)
        ax.set_xlim(ticks[0], ticks[-1]); ax.set_ylim(0, ymax * 1.03)
        ax.set_title(f"({'abcd'[n]}) " + LABEL[case], fontsize=7.5, pad=3)
        allw = np.concatenate([s[2][:, :, i300].ravel() for s in segs]) / 2
        out[case] = dict(median_Gamma_300=float(np.median(allw)), max_Gamma_300=float(allw.max()))
    axs[0].set_ylabel(r"$\omega$ (cm$^{-1}$)")
    h = [Patch(facecolor="#3c3c3c", alpha=0.45, label=r"$\omega\pm\Gamma/2$, 300 K"),
         Patch(facecolor="#9a9a9a", alpha=0.28, label=r"$\omega\pm\Gamma/2$, 1000 K")]
    fig.subplots_adjust(top=0.84)
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(0.5, 0.995), ncol=2, fontsize=6.3, frameon=False)
    save(fig, "fig_linewidth")
    (OUT / "fig_linewidth_data.json").write_text(json.dumps(out, indent=1))


PARITY_SETS = {"quartz": ("SiO2_quartz_lf", "PBE+D3"), "GeO2": ("GeO2_P42mnm_lf_pbe", "PBE"),
               "anatase": ("TiO2_I41amd_lfk_pbe", "PBE"), "Ta2O5": ("Ta2O5_C2c_lf_pbe", "PBE")}


def fig_parity_grid():
    """Dec 23 (user): force correlation, rows = oxides, columns = potentials. Force components of the first 30
    random configurations (0.04 A) relative to the undisplaced supercell, against the training functional of the
    potentials (PBE; PBE+D3 for quartz, with D3 added to the potentials). Data: MatterSim_1to1/parity_dump.py."""
    D = ROOT / "Paper_MatterSim/data/parity"
    pots = ["ms", "mace", "7net", "orb"]
    fig, axs = plt.subplots(4, 4, figsize=(COL2, 7.0), gridspec_kw=dict(wspace=0.1, hspace=0.12))
    out = {}
    for r, case in enumerate(ORDER):
        name, ref = PARITY_SETS[case]
        lim = 0
        for c, pot in enumerate(pots):
            f = D / f"{name}_{pot}.npz"
            ax = axs[r, c]
            if f.exists():
                d = np.load(f)
                A, B = d["f_ref"].ravel(), d["f_mlip"].ravel()
                lim = max(lim, np.abs(A).max(), np.abs(B).max())
                ax.scatter(A, B, s=0.6, color=MCOL[pot], alpha=0.25, lw=0, rasterized=True)
                rel = np.sqrt(np.mean((B - A) ** 2) / np.mean(A ** 2)); sc = A.dot(B) / A.dot(A)
                out.setdefault(case, {})[pot] = dict(rel_err=float(rel), scale=float(sc), n_conf=int(d["f_ref"].shape[0]))
                ax.text(0.05, 0.95, f"{100 * rel:.1f}%\nscale {sc:.3f}", transform=ax.transAxes, ha="left", va="top",
                        fontsize=6, color=INK)
            if r == 0:
                ax.set_title(MLAB[pot], fontsize=7.5, pad=3, color=INK)
            if c:
                ax.set_yticklabels([])
            if r < 3:
                ax.set_xticklabels([])
            ax.tick_params(labelsize=6)
        lim *= 1.05
        for c in range(4):
            ax = axs[r, c]
            ax.plot([-lim, lim], [-lim, lim], color=INK2, lw=0.6, zorder=0)
            ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect("equal")
        axs[r, 0].set_ylabel(LABEL[case] + "\n" + r"$F_{\rm MLIP}$ (eV/Å)", fontsize=7)
        for c in range(4):
            if r == 3:
                axs[r, c].set_xlabel(r"$F_{\rm DFT}$ (eV/Å)", fontsize=7)
        axs[r, 3].text(1.04, 0.5, "vs " + ref, transform=axs[r, 3].transAxes, rotation=90, va="center", fontsize=6.5, color=INK2)
    fig.subplots_adjust(top=0.965, bottom=0.06, left=0.1, right=0.96)
    save(fig, "fig_parity_grid")
    (OUT / "fig_parity_grid_data.json").write_text(json.dumps(out, indent=1))


def fig_dispersions_grid():
    """Dec 23 (user): 4 x 4 grid, rows = oxides, columns = potentials; each panel the reference (black), PBE (grey
    dashed, PBEsol oxides) and one potential, each at its own equilibrium (same band files as fig_dispersions)."""
    pots = ["ms", "mace", "7net", "orb"]
    fig, axs = plt.subplots(4, 4, figsize=(COL2, 7.4), gridspec_kw=dict(wspace=0.12, hspace=0.32))
    for r, case in enumerate(ORDER):
        files = band_files(case)
        segs, tl, tp, xr = load_bands(files["ref"])
        nrow = [len(s[0]) for s in segs]
        W = {k: np.loadtxt(files[k])[:, 1:] for k in METHODS if k in files and files[k].exists()}
        ymax = max(w.max() for w in W.values()) * 1.03
        for c, pot in enumerate(pots):
            ax = axs[r, c]
            for k in ["pbe", "ref", pot]:
                if k not in W:
                    continue
                i0 = 0
                for (xs, _), nr in zip(segs, nrow):
                    ax.plot(xs, W[k][i0:i0 + nr], color=MCOL[k], ls=MLS[k] if k == "pbe" else "-",
                            lw=0.75 if k == "ref" else 0.6, zorder={"pbe": 2, "ref": 3, pot: 4}[k])
                    i0 += nr
            for p in tp:
                ax.axvline(p, color=GRID, lw=0.4, zorder=0)
            ax.set_xticks(tp); ax.set_xticklabels(tl, fontsize=4.6 if case == "Ta2O5" else 5.4)
            ax.tick_params(axis="x", length=0, top=False, pad=1.5); ax.tick_params(axis="y", labelsize=6)
            ax.set_xlim(*xr); ax.set_ylim(0, ymax)
            if c:
                ax.set_yticklabels([])
            if r == 0:
                ax.set_title(MLAB[pot], fontsize=7.5, pad=3, color=INK)
        axs[r, 0].set_ylabel(LABEL[case] + "\n" + r"$\omega$ (cm$^{-1}$)", fontsize=7)
    h = [Line2D([], [], color=MCOL["ref"], lw=1.2, label="reference (PBEsol; quartz PBE+D3)"),
         Line2D([], [], color=MCOL["pbe"], ls=MLS["pbe"], lw=1.2, label="PBE")] + \
        [Line2D([], [], color=MCOL[k], lw=1.2, label=MLAB[k]) for k in pots]
    fig.subplots_adjust(top=0.955, bottom=0.035, left=0.09, right=0.99)
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.962), ncol=6, fontsize=6.3, handlelength=2.4)
    save(fig, "fig_dispersions_grid")


# ---------------------------------------------------------------- QHA
QSRC ={"quartz": "SiO2_quartz_tight", "GeO2": "GeO2_P42mnm_tight", "anatase": "TiO2_I41amd_tight", "Ta2O5": "Ta2O5_C2c_tight"}
QPBE = {"GeO2": "GeO2_P42mnm_pbe", "anatase": "TiO2_I41amd_pbe", "Ta2O5": "Ta2O5_C2c_pbe"}
QTREE = {"ref": ROOT / "QHA", "ms": ROOT / "MatterSim_1to1/QHA", "mace": ROOT / "MLIP_1to1/mace/QHA",
         "7net": ROOT / "MLIP_1to1/7net/QHA", "orb": ROOT / "MLIP_1to1/orb/QHA"}


def fig_qha():
    tmax = {"quartz": 600, "GeO2": 940, "anatase": 940, "Ta2O5": 940}       # quartz: alpha-beta transition at 846 K
    fig, axs = plt.subplots(1, 4, figsize=(COL2, 2.2), gridspec_kw=dict(wspace=0.33))
    for n, (ax, case) in enumerate(zip(axs, ORDER)):
        for k in METHODS:
            if k == "pbe" and case not in QPBE:
                continue
            f = (ROOT / "QHA" / QPBE[case] / "qha_result.json") if k == "pbe" else (QTREE[k] / QSRC[case] / "qha_result.json")
            r = jl(f)
            if r is None:
                continue
            T = np.array(r["T"]); ins = np.array(r["inside_sampled_range"])
            last = T.max() if ins.all() else T[np.argmin(ins)] - 20           # drop the one-sided gradient at the edge
            m = (T > 0) & (T <= min(tmax[case], last))
            ax.plot(T[m], np.array(r["alpha_V"])[m] * 1e6, color=MCOL[k], ls=MLS[k], lw=1.1)
        ax.set_xlim(0, 1000 if case != "quartz" else 650); ax.set_xlabel("$T$ (K)")
        ax.set_ylim(0, None)
        ax.set_title(f"({'abcd'[n]}) " + LABEL[case], fontsize=7.5, pad=3)
    axs[0].set_ylabel(r"$\alpha_V$ (10$^{-6}$ K$^{-1}$)")
    fig.legend(handles=legend_handles(), loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=6, fontsize=6.3,
               handlelength=2.4)
    save(fig, "fig3_qha")


# ---------------------------------------------------------------- kappa at 300 K
COMP = {"quartz": [r"$\perp c$", r"$\parallel c$"], "GeO2": [r"$\perp c$", r"$\parallel c$"],
        "anatase": [r"$\perp c$", r"$\parallel c$"], "Ta2O5": ["$b$", "$a$", "$c^*$"]}


def fig_kappa():
    D = jl(ROOT / "Anharmonic/coherent/dense_table.json")
    fig, axs = plt.subplots(1, 4, figsize=(COL2, 2.3), gridspec_kw=dict(wspace=0.35, width_ratios=[2, 2, 2, 3]))
    w = 0.13
    for n, (ax, case) in enumerate(zip(axs, ORDER)):
        rows = D[case]
        meths = [k for k in METHODS if (k if k != "ref" else "dft") in rows]
        for j, comp in enumerate(COMP[case]):
            for i, k in enumerate(meths):
                r = rows["dft" if k == "ref" else k]
                x = j + (i - (len(meths) - 1) / 2) * (w + 0.015)
                kp, kc = r["kappa_P"][j], r["kappa_C"][j]
                lo, hi = r["kappa_P_fit_range"][j]
                ax.bar(x, kp, width=w, color=MCOL[k], edgecolor="none", zorder=2)
                ax.bar(x, kc, width=w, bottom=kp, color="white", edgecolor=MCOL[k], lw=0.6, hatch="//////", zorder=2)
                ax.plot([x, x], [lo + kc, hi + kc], color=INK, lw=0.6, zorder=3)
        ax.set_xticks(range(len(COMP[case]))); ax.set_xticklabels(COMP[case], fontsize=6.8)
        ax.tick_params(axis="x", length=0, top=False)
        ax.set_xlim(-0.55, len(COMP[case]) - 0.45)
        ax.set_title(f"({'abcd'[n]}) " + LABEL[case], fontsize=7.5, pad=3)
    axs[0].set_ylabel(r"$\kappa$ at 300 K (W m$^{-1}$K$^{-1}$)")
    h = legend_handles("bar") + [Patch(facecolor="white", edgecolor=INK2, hatch="//////", lw=0.6, label=r"$\kappa_C$ (top segment)")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=4, fontsize=6.3)
    save(fig, "fig4_kappa")


# ---------------------------------------------------------------- coherent share vs T
def _trace(m):
    a = np.asarray(m, float)
    return float(np.trace(a) / 3) if a.ndim == 2 else float(np.mean(a))


def share_vs_T(case, k):
    """kappa_C / (kappa_P + kappa_C) of the trace, with the mesh used (see the caption)."""
    C = ROOT / "Anharmonic/coherent"
    if case in ("quartz", "GeO2"):
        kT = jl(C / "results_v2_kc2T.json")[case]
        key = {"quartz": "ols_c5_r0-300_q13x13x12", "GeO2": "ols_c5.5_ffc2_q14x14x21"}[case]
        mk = "dft" if k == "ref" else k
        if mk not in kT or key not in kT[mk]:
            return None
        Td = kT[mk][key]["T"]
        T = sorted(float(t) for t in Td)
        s = [np.mean(Td[f"{t:g}"]["kappa_C_corr"]) / (np.mean(Td[f"{t:g}"]["kappa_P_corr"]) + np.mean(Td[f"{t:g}"]["kappa_C_corr"]))
             for t in T]
        return np.array(T), np.array(s)
    if case == "anatase":
        d = jl(C / "results_anatase_na0.json"); mk = "dft" if k == "ref" else k
        r = d.get(mk, {}).get("ols_c5_r0-90_ffc2_q9x9x9")      # tag of the 17x17x17 NA0 rerun (mesh field = 17 17 17)
    else:
        d = jl(C / "results_v2.json")["Ta2O5"]; mk = "dft" if k == "ref" else k
        key = "ols_c4.5_ffc2_q9x9x11" if mk == "dft" else "ols_c4.5_r0-150_ffc2_q9x9x11"
        r = d.get(mk, {}).get(key)
    if r is None:
        return None
    T = sorted(float(t) for t in r["kappa_P"])
    s = [_trace(r["kappa_C"][f"{t:g}"]) / (_trace(r["kappa_P"][f"{t:g}"]) + _trace(r["kappa_C"][f"{t:g}"])) for t in T]
    return np.array(T), np.array(s)


def fig_coherent():
    fig, axs = plt.subplots(1, 4, figsize=(COL2, 2.2), gridspec_kw=dict(wspace=0.33))
    out = {}
    for n, (ax, case) in enumerate(zip(axs, ORDER)):
        for k in METHODS:
            res = share_vs_T(case, k)
            if res is None:
                continue
            T, s = res
            ax.plot(T, 100 * s, color=MCOL[k], ls=MLS[k], lw=1.1, marker=MMK[k], ms=2.2, markevery=4)
            out.setdefault(case, {})[k] = {f"{t:g}": float(v) for t, v in zip(T, s)}
        ax.set_xlim(0, 1000); ax.set_ylim(0, None); ax.set_xlabel("$T$ (K)")
        ax.set_title(f"({'abcd'[n]}) " + LABEL[case], fontsize=7.5, pad=3)
    axs[0].set_ylabel(r"$\kappa_C/(\kappa_P+\kappa_C)$ (%)")
    fig.legend(handles=legend_handles(), loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=6, fontsize=6.3,
               handlelength=2.4)
    save(fig, "fig5_coherent")
    (OUT / "fig5_coherent_data.json").write_text(json.dumps(out, indent=1))


def kappa_vs_T(case, k):
    """(T, kappa_P, kappa_C), trace/3 in W/mK, on the meshes of fig_coherent (same sources as share_vs_T)."""
    C = ROOT / "Anharmonic/coherent"
    mk = "dft" if k == "ref" else k
    if case in ("quartz", "GeO2"):
        kT = jl(C / "results_v2_kc2T.json")[case]
        key = {"quartz": "ols_c5_r0-300_q13x13x12", "GeO2": "ols_c5.5_ffc2_q14x14x21"}[case]
        if mk not in kT or key not in kT[mk]:
            return None
        Td = kT[mk][key]["T"]
        T = sorted(float(t) for t in Td)
        kp = [np.mean(Td[f"{t:g}"]["kappa_P_corr"]) for t in T]
        kc = [np.mean(Td[f"{t:g}"]["kappa_C_corr"]) for t in T]
        return np.array(T), np.array(kp), np.array(kc)
    if case == "anatase":
        r = jl(C / "results_anatase_na0.json").get(mk, {}).get("ols_c5_r0-90_ffc2_q9x9x9")
    else:
        key = "ols_c4.5_ffc2_q9x9x11" if mk == "dft" else "ols_c4.5_r0-150_ffc2_q9x9x11"
        r = jl(C / "results_v2.json")["Ta2O5"].get(mk, {}).get(key)
    if r is None:
        return None
    T = sorted(float(t) for t in r["kappa_P"])
    return (np.array(T), np.array([_trace(r["kappa_P"][f"{t:g}"]) for t in T]),
            np.array([_trace(r["kappa_C"][f"{t:g}"]) for t in T]))


def fig_kappaT():
    """SI figure (Dec 20): total kappa_P + kappa_C (trace/3) vs T, fixed volume and force constants."""
    fig, axs = plt.subplots(1, 4, figsize=(COL2, 2.2), gridspec_kw=dict(wspace=0.36))
    out = {}
    for n, (ax, case) in enumerate(zip(axs, ORDER)):
        for k in METHODS:
            res = kappa_vs_T(case, k)
            if res is None:
                continue
            T, kp, kc = res
            m = T >= 100
            ax.plot(T[m], (kp + kc)[m], color=MCOL[k], ls=MLS[k], lw=1.1, marker=MMK[k], ms=2.2, markevery=4)
            out.setdefault(case, {})[k] = {f"{t:g}": [float(a), float(b)] for t, a, b in zip(T, kp, kc)}
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(100, 1000)
        ax.set_xticks([100, 200, 300, 500, 1000]); ax.set_xticklabels(["100", "200", "300", "500", "1000"])
        ax.minorticks_off(); ax.set_xlabel("$T$ (K)")
        ax.set_title(f"({'abcd'[n]}) " + LABEL[case], fontsize=7.5, pad=3)
    axs[0].set_ylabel(r"$\kappa_P+\kappa_C$ (W m$^{-1}$ K$^{-1}$)")
    fig.legend(handles=legend_handles(), loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=6, fontsize=6.3,
               handlelength=2.4)
    save(fig, "figS1_kappaT")
    (OUT / "figS1_kappaT_data.json").write_text(json.dumps(out, indent=1))


# ---------------------------------------------------------------- cumulative kappa_P (Dec 22)
CUM_RUNS = {  # densest meshes of Table 3 (anatase: no long-range correction); {m} = "" (reference) or _pbe, _ms, ...
    "quartz": "v2_kc2/SiO2_quartz_lf{m}/ols_c5_r0-300_q16x16x15",
    "GeO2": "v2_kc2/GeO2_P42mnm_lf{m}/ols_c5.5_ffc2_q17x17x26",
    "anatase": "anatase_na0/TiO2_I41amd_lfk{m}/ols_c5_r0-90_ffc2_q17x17x17_na0",
    "Ta2O5": "v2_kc2/Ta2O5_C2c_lf{m}/ols_c4.5{r}_ffc2_q11x11x13",
}


def fig_cumulative():
    """SI figure (Dec 22): cumulative kappa_P (trace/3) at 300 K vs phonon frequency, every method, from the
    mode-resolved data of the ALAMODE 2.0.2 h5 files (kappa_modes.py)."""
    from kappa_modes import cumulative
    import glob
    C = ROOT / "Anharmonic/coherent"
    fig, axs = plt.subplots(1, 4, figsize=(COL2, 2.2), gridspec_kw=dict(wspace=0.36))
    out = {}
    for n, (ax, case) in enumerate(zip(axs, ORDER)):
        for k in METHODS:
            m = "" if k == "ref" else f"_{k}"
            r = "" if k == "ref" else "_r0-150"
            fs = glob.glob(str(C / CUM_RUNS[case].format(m=m, r=r) / "*.kappa.h5"))
            if not fs:
                continue
            w, cum = cumulative(fs[0])
            ax.plot(w, cum, color=MCOL[k], ls=MLS[k], lw=1.1)
            half = float(w[np.searchsorted(cum, 0.5 * cum[-1])])
            out.setdefault(case, {})[k] = dict(file=str(Path(fs[0]).relative_to(REPO)), kappa_P=float(cum[-1]), half_freq=half,
                                               frac_600=float(cum[np.searchsorted(w, 600.0) - 1] / cum[-1]),
                                               cum_at={str(x): float(cum[np.searchsorted(w, x) - 1]) for x in (50, 100, 150, 200, 300)})
        ax.set_xlim(0, 600); ax.set_ylim(bottom=0)
        ax.set_xlabel(r"$\omega$ (cm$^{-1}$)")
        ax.set_title(f"({'abcd'[n]}) " + LABEL[case], fontsize=7.5, pad=3)
    axs[0].set_ylabel(r"cumulative $\kappa_P$ (W m$^{-1}$ K$^{-1}$)")
    fig.legend(handles=legend_handles(), loc="lower center", bbox_to_anchor=(0.5, 0.99), ncol=6, fontsize=6.3,
               handlelength=2.4)
    save(fig, "figS_cumulative")
    (OUT / "figS_cumulative_data.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, f in (("dispersions", fig_dispersions), ("qha", fig_qha), ("kappa", fig_kappa), ("coherent", fig_coherent), ("kappaT", fig_kappaT),
                    ("cumulative", fig_cumulative), ("dispgrid", fig_dispersions_grid), ("paritygrid", fig_parity_grid), ("linewidth", fig_linewidth)):
        if which in (name, "all"):
            f(); print("done", name)
