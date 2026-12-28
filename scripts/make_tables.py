"""LaTeX tables of the multi-model comparison (Paper_MatterSim/tables/*.tex, \\input by main.tex).

Sources (Dec 11 revision; the MatterSim-only version is make_tables_ms_draft.py):
  MLIP_1to1/analysis/compare_all.json   structure, elastic, parity, QHA (Gamma-corrected), benchmark
  Anharmonic/coherent/dense_table.json  kappa_P, fit range, kappa_C on the densest meshes (Section 7.6 of PAPER_PLAN)
  QHA/<name>_pbe/qha_result.json        PBE QHA (missing sets are shown as pending)
Dec 13: generic article template (booktabs rules); main text: structure, qha, kappa (compact); SI: parity,
kappa_full, kc_mesh, bench.
usage: python3 make_tables.py
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "data"     # repository layout: data/ mirrors the original tree
REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "tables"
ORDER = ["quartz", "GeO2", "anatase", "Ta2O5"]
HEAD = {"quartz": r"$\alpha$-SiO$_2$", "GeO2": r"r-GeO$_2$", "anatase": r"a-TiO$_2$", "Ta2O5": r"Ta$_2$O$_5$"}
MODELS = ["ms", "mace", "7net", "orb"]
MLAB = {"ms": "MatterSim", "mace": "MACE", "7net": "SevenNet", "orb": "Orb"}
PKEY = {"quartz": "SiO2_quartz_lf", "GeO2": "GeO2_P42mnm_lf", "anatase": "TiO2_I41amd_lfk", "Ta2O5": "Ta2O5_C2c_lf"}
QKEY = {"quartz": "SiO2_quartz_tight", "GeO2": "GeO2_P42mnm_tight", "anatase": "TiO2_I41amd_tight", "Ta2O5": "Ta2O5_C2c_tight"}
QPBE = {"GeO2": "GeO2_P42mnm_pbe", "anatase": "TiO2_I41amd_pbe", "Ta2O5": "Ta2O5_C2c_pbe"}
PENDING = r"\todo{pending}"
DASH = "--"


def jl(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def num(v, fmt="{:.0f}"):
    s = fmt.format(v)
    return f"${s}$" if s.startswith("-") else s


def ref_label(m):
    return "PBE+D3" if m == "quartz" else "PBEsol"


def tab_structure(c):
    """Volume of the conventional/primitive cell used in the paper (A^3) and VRH K, G (GPa) per method."""
    out = [r"\begin{tabular}{llcccccc}",
           r" & & Ref. & PBE & " + " & ".join(MLAB[k] for k in MODELS) + r" \\", r"\colrule"]
    for m in ORDER:
        s, e = c["structure"][m], c["elastic"][m]
        rows = [(r"$V$ (\AA$^3$)", lambda k: f"{s[k]['V']:.2f}" if k in s else DASH),
                (r"$K$ (GPa)", lambda k: f"{e[k]['KH']:.1f}" if k in e else DASH),
                (r"$G$ (GPa)", lambda k: f"{e[k]['GH']:.1f}" if k in e else DASH)]
        for n, (lab, f) in enumerate(rows):
            first = (HEAD[m] + f" ({ref_label(m)})") if n == 0 else ""
            out.append(f"{first} & {lab} & " + " & ".join(f(k) for k in ["dft", "pbe"] + MODELS) + r" \\")
        if m != ORDER[-1]:
            out.append(r"\colrule")
    out.append(r"\end{tabular}")
    return "\n".join(out)


def _p(x):
    return f"{x['rel_err']:.3f} ({x['scale_fit']:.3f})"


def tab_parity(c):
    """Relative rms force error (least-squares scale) of each model: vs the reference, and vs PBE."""
    P = c["parity"]
    out = [r"\begin{tabular}{llcccc}", r" & comparison & " + " & ".join(MLAB[k] for k in MODELS) + r" \\", r"\colrule"]
    for m in ORDER:
        rows = []
        g = "random 0.04 A"
        rows.append((f"vs {ref_label(m)}", [_p(P[k]["vs_dft"][PKEY[m]][g]) for k in MODELS]))
        if m != "quartz":
            gx = g if g in P["ms"]["vs_pbe"][PKEY[m] + "_pbex"] else "harmonic 0.02 A"
            tag = "" if gx == g else r"$^a$"
            rows.append((r"vs PBE, same configurations" + tag,
                         [_p(P[k]["vs_pbe"][PKEY[m] + "_pbex"][gx]["mlip_vs_pbe"]) for k in MODELS]))
            rows.append((r"vs PBE, PBE equilibrium", [_p(P[k]["vs_pbe"][PKEY[m] + "_pbe"][g]["mlip_vs_pbe"]) for k in MODELS]))
            pp = P["ms"]["vs_pbe"][PKEY[m] + "_pbex"][gx]["pbe_vs_pbesol"]
            rows.append((r"PBE vs PBEsol" + tag, [_p(pp)] + [""] * 3))
        for n, (lab, cells) in enumerate(rows):
            out.append(f"{HEAD[m] if n == 0 else ''} & {lab} & " + " & ".join(cells) + r" \\")
        if m != ORDER[-1]:
            out.append(r"\colrule")
    out.append(r"\end{tabular}")
    return "\n".join(out)


def _qha300(r):
    T = np.array(r["T"]); i = int(np.argmin(abs(T - 300)))
    return r["alpha_V"][i] * 1e6, r["B_GPa"][i], r["lattice"]["alpha_a"][i] * 1e6, r["lattice"]["alpha_c"][i] * 1e6


def _valid(r):
    T = np.array(r["T"]); ok = np.array(r["inside_sampled_range"])
    return T.max() if ok.all() else T[np.argmin(ok)] - (T[1] - T[0])


def tab_qha(c):
    """alpha_V (1e-6/K) / B_T (GPa) at 300 K; anatase alpha_a / alpha_c; highest T inside the sampled volumes."""
    Q = c["qha"]
    trees = {"dft": ROOT / "QHA", "ms": ROOT / "MatterSim_1to1/QHA", "mace": ROOT / "MLIP_1to1/mace/QHA",
             "7net": ROOT / "MLIP_1to1/7net/QHA", "orb": ROOT / "MLIP_1to1/orb/QHA"}
    out = [r"\begin{tabular}{llcccccc}", r" & & Ref. & PBE & " + " & ".join(MLAB[k] for k in MODELS) + r" \\", r"\colrule"]
    for m in ORDER:
        cells = {"a": [], "an": [], "v": []}
        for k in ["dft", "pbe"] + MODELS:
            if k == "pbe":
                r = jl(ROOT / "QHA" / QPBE[m] / "qha_result.json") if m in QPBE else None
                if m == "quartz":
                    cells["a"].append(DASH); cells["an"].append(DASH); cells["v"].append(DASH); continue
                if r is None:
                    cells["a"].append(PENDING); cells["an"].append(PENDING); cells["v"].append(PENDING); continue
            else:
                r = jl(trees[k] / QKEY[m] / "qha_result.json")
            aV, B, aa, ac = _qha300(r)
            cells["a"].append(f"{aV:.1f} / {B:.0f}")
            cells["an"].append(f"{aa:.1f} / {ac:.1f}")
            cells["v"].append(f"{_valid(r):.0f}")
        out.append(f"{HEAD[m]} & $\\alpha_V$ / $B_T$ & " + " & ".join(cells["a"]) + r" \\")
        if m == "anatase":
            out.append(r" & $\alpha_a$ / $\alpha_c$ & " + " & ".join(cells["an"]) + r" \\")
        out.append(r" & $T_{\max}$ (K) & " + " & ".join(cells["v"]) + r" \\")
        if m != ORDER[-1]:
            out.append(r"\colrule")
    out.append(r"\end{tabular}")
    return "\n".join(out)


def tab_kappa():
    """Dense-mesh kappa_P (fit range), kappa_C, coherent share and total relative to the reference."""
    D = jl(ROOT / "Anharmonic/coherent/dense_table.json")
    mesh = {"quartz": r"$16\times16\times15$", "GeO2": r"$17\times17\times26$", "anatase": r"$17\times17\times17$",
            "Ta2O5": r"$11\times11\times13$"}
    comp = {"quartz": r"$\perp c$ / $\parallel c$", "GeO2": r"$\perp c$ / $\parallel c$", "anatase": r"$\perp c$ / $\parallel c$",
            "Ta2O5": r"$b$ / $a$ / $c^*$"}
    out = [r"\begin{tabular}{llccccc}",
           r" & & $\kappa_P$ & $\kappa_P$ range & $\kappa_C$ & $\kappa_C/\kappa$ (\%) & $\kappa/\kappa_{\rm ref}$ \\", r"\colrule"]
    for m in ORDER:
        rows = D[m]
        out.append(f"\\multicolumn{{7}}{{l}}{{{HEAD[m]}, {comp[m]}, {mesh[m]}}}" + r" \\")
        for k in ["dft", "pbe"] + MODELS:
            if k not in rows:
                continue
            r = rows[k]; ref = rows["dft"]["total"]
            lab = {"dft": ref_label(m), "pbe": "PBE"}.get(k, MLAB.get(k))
            kp = " / ".join(f"{x:.2f}" for x in r["kappa_P"])
            rg = " / ".join(f"{a:.2f}--{b:.2f}" for a, b in r["kappa_P_fit_range"])
            kc = " / ".join(f"{x:.3f}" for x in r["kappa_C"])
            sh = " / ".join(f"{100 * x:.1f}" for x in r["share_C"])
            rt = " / ".join(f"{a / b:.2f}" for a, b in zip(r["total"], ref))
            out.append(f" & {lab} & {kp} & {rg} & {kc} & {sh} & {rt}" + r" \\")
        if m != ORDER[-1]:
            out.append(r"\colrule")
    out.append(r"\end{tabular}")
    return "\n".join(out)


def tab_kappa_main():
    """Main-text kappa table: total kappa_P + kappa_C, coherent share, total relative to the reference and to PBE."""
    D = jl(ROOT / "Anharmonic/coherent/dense_table.json")
    comp = {"quartz": r"$\perp c$ / $\parallel c$", "GeO2": r"$\perp c$ / $\parallel c$",
            "anatase": r"$\perp c$ / $\parallel c$", "Ta2O5": r"$b$ / $a$ / $c^*$"}
    out = [r"\begin{tabular}{lcccc}",
           r" & $\kappa$ (\WmK) & $\kappa_C/\kappa$ (\%) & $\kappa/\kappa_{\rm ref}$ & $\kappa/\kappa_{\rm PBE}$ \\",
           r"\colrule"]
    for m in ORDER:
        rows = D[m]
        out.append(f"\\multicolumn{{5}}{{l}}{{{HEAD[m]}, {comp[m]}}}" + r" \\")
        for k in ["dft", "pbe"] + MODELS:
            if k not in rows:
                continue
            r = rows[k]; ref = rows["dft"]["total"]; pbe = rows.get("pbe", {}).get("total")
            lab = {"dft": ref_label(m), "pbe": "PBE"}.get(k, MLAB.get(k))
            tot = " / ".join(f"{x:.2f}" for x in r["total"])
            sh = " / ".join(f"{100 * x:.1f}" for x in r["share_C"])
            rt = " / ".join(f"{a / b:.2f}" for a, b in zip(r["total"], ref))
            rp = DASH if (pbe is None or k in ("dft", "pbe")) else " / ".join(f"{a / b:.2f}" for a, b in zip(r["total"], pbe))
            out.append(f"\\quad {lab} & {tot} & {sh} & {rt} & {rp}" + r" \\")
        if m != ORDER[-1]:
            out.append(r"\colrule")
    out.append(r"\end{tabular}")
    return "\n".join(out)


def tab_kc_mesh():
    """SI: corrected kappa_C (W/mK) on the three meshes for quartz and GeO2, as min-max range per method."""
    K = jl(ROOT / "Anharmonic/coherent/results_v2_kc2.json")
    meshes = {"quartz": r"$10\times10\times9$, $13\times13\times12$, $16\times16\times15$",
              "GeO2": r"$11\times11\times16$, $14\times14\times21$, $17\times17\times26$"}
    out = [r"\begin{tabular}{lcc}", r" & $\perp c$ & $\parallel c$ \\", r"\colrule"]
    for m in ("quartz", "GeO2"):
        out.append(f"\\multicolumn{{3}}{{l}}{{{HEAD[m]}; meshes {meshes[m]}}}" + r" \\")
        for k in ["dft", "pbe"] + MODELS:
            if k not in K[m]:
                continue
            v = [r["kappa_C_corr"] for r in K[m][k].values()]
            assert len(v) == 3
            per = [x[0] for x in v]; par = [x[2] for x in v]
            lab = {"dft": ref_label(m), "pbe": "PBE"}.get(k, MLAB.get(k))
            out.append(f"\\quad {lab} & {min(per):.3f}--{max(per):.3f} & {min(par):.3f}--{max(par):.3f}" + r" \\")
        if m != "GeO2":
            out.append(r"\colrule")
    out.append(r"\end{tabular}")
    return "\n".join(out)


# ---------------------------------------------------------------- SI tables added Dec 20
METH = ["dft", "pbe"] + MODELS
CELLPAR = {"quartz": [("a", 0), ("c", 2)], "GeO2": [("a", 0), ("c", 2)], "anatase": [("a", 0), ("c", 2)],
           "Ta2O5": [("a", 0), ("b", 1), ("c", 2), (r"\beta", 4)]}
CIJ = {"quartz": ["11", "33", "44", "66", "12", "13", "14"], "GeO2": ["11", "33", "44", "66", "12", "13"],
       "anatase": ["11", "33", "44", "66", "12", "13"],
       "Ta2O5": ["11", "22", "33", "44", "55", "66", "12", "13", "23", "14", "24", "34", "56"]}
BORN = {"quartz": ("SiO2_quartz_lf", None, "q10x10x9"), "GeO2": ("GeO2_P42mnm_lf", "GeO2_P42mnm_lf_pbe", "q14x14x21"),
        "anatase": ("TiO2_I41amd_lfk", "TiO2_I41amd_lfk_pbe", "q11x11x11"), "Ta2O5": ("Ta2O5_C2c_lf", "Ta2O5_C2c_lf_pbe", "q9x9x11")}
CAT = {"quartz": "Si", "GeO2": "Ge", "anatase": "Ti", "Ta2O5": "Ta"}


def _hdr(ncol_extra=""):
    return r" & & Ref. & PBE & " + " & ".join(MLAB[k] for k in MODELS) + r" \\"


def tab_lattice(c):
    """SI: lattice parameters (A, degrees) of the conventional cells, each method at its own equilibrium."""
    out = [r"\begin{tabular}{llcccccc}", _hdr(), r"\colrule"]
    for m in ORDER:
        S = c["structure"][m]
        for n, (lab, i) in enumerate(CELLPAR[m]):
            fmt = "{:.2f}" if i >= 3 else "{:.4f}"
            cells = [fmt.format(S[k]["cellpar"][i]) if k in S else DASH for k in METH]
            unit = "($^\\circ$)" if i >= 3 else "(\\AA)"
            out.append(f"{HEAD[m] + f' ({ref_label(m)})' if n == 0 else ''} & ${lab}$ {unit} & " + " & ".join(cells) + r" \\")
        if m != ORDER[-1]:
            out.append(r"\colrule")
    out.append(r"\end{tabular}")
    return "\n".join(out)


def tab_structure_merged(c):
    """Main Table 1 (Dec 23 layout, generator added Dec 28): lattice parameters of tab_lattice followed by the
    V, K, G rows of tab_structure, one block per oxide."""
    lat = tab_lattice(c).splitlines()[3:-1]
    st = tab_structure(c).splitlines()[3:-1]
    def blocks(lines):
        out, cur = [], []
        for l in lines:
            if l == r"\colrule":
                out.append(cur); cur = []
            else:
                cur.append(l)
        return out + [cur]
    out = [r"\begin{tabular}{llcccccc}", _hdr(), r"\colrule"]
    for n, (bl, bs) in enumerate(zip(blocks(lat), blocks(st))):
        bs = [" &" + l.split("&", 1)[1] for l in bs]          # the oxide label is already on the first lattice row
        out += bl + bs
        if n < len(ORDER) - 1:
            out.append(r"\colrule")
    out.append(r"\end{tabular}")
    return "\n".join(out)


def tab_elastic_full(c):
    """SI: relaxed-ion elastic constants C_ij (GPa, Voigt notation, Cartesian frame of the calculation)."""
    out = [r"\begin{tabular}{llcccccc}", _hdr(), r"\colrule"]
    for m in ORDER:
        E = c["elastic"][m]
        for n, ij in enumerate(CIJ[m]):
            i, j = int(ij[0]) - 1, int(ij[1]) - 1
            cells = [num(E[k]["C_relaxed"][i][j], "{:.1f}") if k in E else DASH for k in METH]
            out.append(f"{HEAD[m] if n == 0 else ''} & $C_{{{ij}}}$ & " + " & ".join(cells) + r" \\")
        if m != ORDER[-1]:
            out.append(r"\colrule")
    out.append(r"\end{tabular}")
    return "\n".join(out)


def tab_linexp(c):
    """SI: linear expansion coefficients at 300 K (1e-6/K) from the static cell shapes interpolated to V(T)."""
    trees = {"dft": ROOT / "QHA", "ms": ROOT / "MatterSim_1to1/QHA", "mace": ROOT / "MLIP_1to1/mace/QHA",
             "7net": ROOT / "MLIP_1to1/7net/QHA", "orb": ROOT / "MLIP_1to1/orb/QHA"}
    comps = {"quartz": "ac", "GeO2": "ac", "anatase": "ac", "Ta2O5": "abc"}
    out = [r"\begin{tabular}{llcccccc}", _hdr(), r"\colrule"]
    for m in ORDER:
        res = {}
        for k in METH:
            if k == "pbe":
                r = jl(ROOT / "QHA" / QPBE[m] / "qha_result.json") if m in QPBE else None
            else:
                r = jl(trees[k] / QKEY[m] / "qha_result.json")
            if r is not None:
                T = np.array(r["T"]); res[k] = (r, int(np.argmin(abs(T - 300))))
        for n, x in enumerate(comps[m]):
            cells = [num(res[k][0]["lattice"][f"alpha_{x}"][res[k][1]] * 1e6, "{:.1f}") if k in res else DASH for k in METH]
            out.append(f"{HEAD[m] if n == 0 else ''} & $\\alpha_{x}$ & " + " & ".join(cells) + r" \\")
        if m != ORDER[-1]:
            out.append(r"\colrule")
    out.append(r"\end{tabular}")
    return "\n".join(out)


def _born(path):
    v = np.loadtxt(path)
    eps, Z = v[:3], v[3:].reshape(-1, 3, 3)
    tr = np.trace(Z, axis1=1, axis2=2)
    zc = np.mean([np.diag(z) for z in Z[tr > 0]], axis=0)
    zo = np.mean([np.diag(z) for z in Z[tr < 0]], axis=0)
    return np.diag(eps), zc, zo


def tab_born():
    """SI: high-frequency dielectric constants and Born effective charges (diagonal, averaged over atoms of a
    species), from the BORNINFO files used in the calculations; reference (PBEsol, quartz PBE+D3) and PBE."""
    sel = {"quartz": [0, 2], "GeO2": [0, 2], "anatase": [0, 2], "Ta2O5": [0, 1, 2]}
    lab = {0: "xx", 1: "yy", 2: "zz"}
    out = [r"\begin{tabular}{lllcc}", r" & & & Ref. & PBE \\", r"\colrule"]
    for m in ORDER:
        ref, pbe, q = BORN[m]
        A = _born(ROOT / "Anharmonic" / ref / "kappa" / q / "BORNINFO")
        B = _born(ROOT / "Anharmonic" / pbe / "kappa" / q / "BORNINFO") if pbe else None
        comp = " / ".join(lab[i] for i in sel[m])
        rows = [(r"$\varepsilon_\infty$", 0), (f"$Z^*$({CAT[m]})", 1), (r"$Z^*$(O)", 2)]
        for n, (name, w) in enumerate(rows):
            f = lambda X: " / ".join(num(X[w][i], "{:.2f}") for i in sel[m])
            out.append(f"{HEAD[m] if n == 0 else ''} & {name} & {comp} & {f(A)} & {f(B) if B else DASH}" + r" \\")
        if m != ORDER[-1]:
            out.append(r"\colrule")
    out.append(r"\end{tabular}")
    return "\n".join(out)


def _bands(f):
    return np.loadtxt(f)[:, 1:]


def tab_phon(c):
    """SI: rms frequency difference (cm^-1) along the dispersion paths: vs PBE (GeO2, anatase, Ta2O5), vs PBEsol, and
    vs PBE+D3 for quartz (computed here from the .bands files of Fig. 1)."""
    P = c["phon"]
    name = {"ms": "MatterSim", "mace": "MACE", "7net": "SevenNet", "orb": "Orb"}
    out = [r"\begin{tabular}{llccccc}",
           r" & & PBEsol & " + " & ".join(MLAB[k] for k in MODELS) + r" \\", r"\colrule"]
    qref = _bands(ROOT / "Paper/data/phon/quartz/quartz.bands")
    qf = {"ms": ROOT / "MatterSim_1to1/phon/quartz/quartz.bands",
          **{k: ROOT / f"MLIP_1to1/{k}/phon/quartz/quartz.bands" for k in ("mace", "7net", "orb")}}
    cells = []
    for k in MODELS:
        w = _bands(qf[k]); assert w.shape == qref.shape
        cells.append(f"{np.sqrt(np.mean((w - qref) ** 2)):.1f}")
    out.append(f"{HEAD['quartz']} & vs PBE+D3 & {DASH} & " + " & ".join(cells) + r" \\")
    out.append(r"\colrule")
    for m in ("GeO2", "anatase", "Ta2O5"):
        for n, (lab, key) in enumerate((("vs PBE", "rms_vs_PBE"), ("vs PBEsol", "rms_vs_PBEsol"))):
            first = P[m]["PBEsol"].get("rms_vs_PBE") if key == "rms_vs_PBE" else None
            c0 = f"{first:.1f}" if first is not None else DASH
            cells = [f"{P[m][name[k]][key]:.1f}" for k in MODELS]
            out.append(f"{HEAD[m] if n == 0 else ''} & {lab} & {c0} & " + " & ".join(cells) + r" \\")
        if m != "Ta2O5":
            out.append(r"\colrule")
    out.append(r"\end{tabular}")
    return "\n".join(out)


def booktabs(txt):
    """revtex-style table body -> booktabs (top/bottom rules, \\colrule -> \\midrule)."""
    lines = txt.splitlines()
    assert lines[0].startswith(r"\begin{tabular}") and lines[-1] == r"\end{tabular}"
    body = [l.replace(r"\colrule", r"\midrule").replace(r"\hline", r"\midrule") for l in lines[1:-1]]
    return "\n".join([lines[0], r"\toprule"] + body + [r"\bottomrule", lines[-1]])


def tab_bench(c):
    """Seconds per energy+forces+stress call, 24 threads, median of 5 (MLIP_1to1/benchmark)."""
    B = c["bench"]
    small, large = ["anatase_216", "quartz_243", "Ta2O5_252"], ["anatase_864", "quartz_900", "Ta2O5_896"]
    prec = {"ms": "float32", "mace": "float64", "7net": "float32", "orb": "float32-highest"}
    ms_pa = np.mean([B["ms"]["24"][s]["us_atom"] for s in large + ["GeO2_1050"]])
    out = [r"\begin{tabular}{lcccccc}",
           r" & precision & 216--252 atoms & 864--900 atoms & 1050 atoms & per atom & memory (GB) \\", r"\colrule"]
    for k in MODELS:
        b = B[k]["24"]
        lo = [b[s]["s"] for s in small]; hi = [b[s]["s"] for s in large]
        pa = np.mean([b[s]["us_atom"] for s in large + ["GeO2_1050"]]) / ms_pa
        out.append(f"{MLAB[k]} & {prec[k]} & {min(lo):.2f}--{max(lo):.2f} & {min(hi):.2f}--{max(hi):.2f} & "
                   f"{b['GeO2_1050']['s']:.2f} & {pa:.1f} & {B[k]['24']['peak_rss_GB']:.1f}" + r" \\")
    out.append(r"\end{tabular}")
    return "\n".join(out)


def tab_fc3swap(c):
    """SI (Dec 25): PBE harmonic constants + third-order constants of each potential (Anharmonic/coherent/fc3swap,
    analysed by scripts/lw_overlap.py -> figures/lw_overlap_data.json), 300 K. Linewidth medians and kappa_C on the
    meshes of Fig. 5 (the kappa_C of GeO2 on the densest mesh changes by up to 41% between meshes), kappa_P on the
    densest meshes. lambda^2: square of the least-squares force scale factor vs PBE at the PBE equilibrium (Table S5)."""
    L = jl(REPO / "figures/lw_overlap_data.json")
    P = c["parity"]
    out = [r"\begin{tabular}{llcccccc}",
           r" & & $\Gamma_{\rm sw}/\Gamma_{\rm PBE}$ & $\lambda^2$ & $\Gamma/\Gamma_{\rm sw}$ & "
           r"$\kappa_{P,{\rm sw}}/\kappa_{P,{\rm PBE}}$ & $\kappa_P/\kappa_{P,{\rm sw}}$ & "
           r"$\kappa_{C,{\rm sw}}/\kappa_{C,{\rm PBE}}$ \\", r"\colrule"]
    cases = ["GeO2", "anatase", "Ta2O5"]
    for m in cases:
        S = L[m]["fc3swap"]
        for n, k in enumerate(MODELS):
            t, d = S["tscan"][k]["300"], S["dense"][k]["300"]
            q25, q75 = t["Gamma_swap_over_pbe_q25_q75"]
            lam = P[k]["vs_pbe"][PKEY[m] + "_pbe"]["random 0.04 A"]["mlip_vs_pbe"]["scale_fit"]
            out.append(f"{HEAD[m] if n == 0 else ''} & {MLAB[k]} & {t['Gamma_swap_over_pbe_median']:.2f} "
                       f"({q25:.2f}--{q75:.2f}) & {lam ** 2:.2f} & {t['Gamma_pot_over_swap_median']:.2f} & "
                       f"{d['kP_swap_over_pbe']:.2f} & {d['kP_pot_over_swap']:.2f} & {t['kC_swap_over_pbe']:.2f}" + r" \\")
        if m != cases[-1]:
            out.append(r"\colrule")
    out.append(r"\end{tabular}")
    return "\n".join(out)


def main():
    c = jl(ROOT / "MLIP_1to1/analysis/compare_all.json")
    OUT.mkdir(exist_ok=True)
    for name, txt in (("structure", tab_structure(c)), ("parity", tab_parity(c)), ("qha", tab_qha(c)),
                      ("kappa", tab_kappa_main()), ("kappa_full", tab_kappa()), ("kc_mesh", tab_kc_mesh()),
                      ("bench", tab_bench(c)), ("lattice", tab_lattice(c)), ("elastic_full", tab_elastic_full(c)),
                      ("linexp", tab_linexp(c)), ("born", tab_born()), ("phon", tab_phon(c)), ("structure_merged", tab_structure_merged(c)),
                      ("fc3swap", tab_fc3swap(c))):
        txt = booktabs(txt)
        (OUT / f"{name}.tex").write_text(txt + "\n")
        print(f"tables/{name}.tex: {len(txt.splitlines())} lines")


if __name__ == "__main__":
    main()
