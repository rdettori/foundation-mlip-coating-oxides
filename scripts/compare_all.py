"""Dec 1: multi-model comparison for the uMLIP paper (generalizes MatterSim_1to1/compare.py).
Columns: DFT reference of the paper (PBEsol; quartz PBE+D3(BJ)), PBE (the three PBEsol oxides, PBE_ref/README.md),
MatterSim, MACE-MPA-0, SevenNet-MF-ompa, Orb-v3. Everything is read from the result files of each pipeline; missing
entries (runs in progress) are left out. Writes MLIP_1to1/analysis/compare_all.json and prints the tables.
usage: python3 compare_all.py
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "data"     # repository layout: data/ mirrors the original tree
REPO = Path(__file__).resolve().parents[1]
AN = ROOT / "Anharmonic"
OUTD = ROOT / "MLIP_1to1/analysis"
KEY = {"quartz": "SiO2_quartz", "GeO2": "GeO2_P42mnm", "anatase": "TiO2_I41amd", "Ta2O5": "Ta2O5_C2c"}
ORDER = ["quartz", "GeO2", "anatase", "Ta2O5"]
PBE_RELAX = {"GeO2": "GeO2/P42mnm", "anatase": "TiO2/I41amd", "Ta2O5": "Ta2O5/C2c"}
# tag: (label, root of the 1:1 tree, suffix of the Anharmonic data sets)
MLIPS = {"ms": ("MatterSim v1.0.0-5M", ROOT / "MatterSim_1to1", "_ms"),
         "mace": ("MACE-MPA-0", ROOT / "MLIP_1to1/mace", "_mace"),
         "7net": ("SevenNet-MF-ompa", ROOT / "MLIP_1to1/7net", "_7net"),
         "orb": ("Orb-v3-cons-inf-mpa", ROOT / "MLIP_1to1/orb", "_orb")}
COLS = ["dft", "pbe"] + list(MLIPS)
LABEL = {"dft": "DFT ref", "pbe": "PBE", **{k: v[0] for k, v in MLIPS.items()}}
# Table III convention (compare.py): data set, scan file (DFT/PBE), scan file (uMLIP), estimate (method, cutoff), components
KAPPA = {"quartz": ("SiO2_quartz_lf", "scan_q10x10x9_r0-300.json", "scan_q10x10x9_r0-300.json", ("ols", 5.0), (0, 2)),
         "GeO2": ("GeO2_P42mnm_lf", "scan_q11x11x16_ffc2.json", "scan_q11x11x16_ffc2.json", ("ols", 5.5), (0, 2)),
         "anatase": ("TiO2_I41amd_lfk", "scan_q9x9x9_r0-90_ffc2.json", "scan_q9x9x9_r0-90_ffc2.json", ("ols", 5.0), (0, 2)),
         "Ta2O5": ("Ta2O5_C2c_lf", "scan_q7x7x9_ffc2.json", "scan_q7x7x9_r0-150_ffc2.json", ("ols", 4.5), (0, 1, 2))}
COMP = {"quartz": ("perp c", "par c"), "GeO2": ("perp c", "par c"), "anatase": ("perp c", "par c"), "Ta2O5": ("b", "a", "c*")}
BENCH = {"ms": "ms", "mace": "mace64", "7net": "7net", "orb": "orb"}


def jl(p):
    p = Path(p)
    return json.loads(p.read_text()) if p.exists() else None


def structure():
    out = {c: {} for c in ORDER}
    ms = jl(ROOT / "MatterSim_1to1/eq/relax.json")
    for c in ORDER:
        r = ms[KEY[c]]["relaxdir"]
        out[c]["dft"] = dict(V=r["dft_V_A3"], cellpar=r["dft_cellpar"])
        if c in PBE_RELAX and (p := jl(ROOT / "VASP/ISIF3_PBE" / PBE_RELAX[c] / "relax.json")):
            out[c]["pbe"] = dict(V=p["V_A3"], cellpar=p["cellpar"])
        for t, (_, root, _) in MLIPS.items():
            if (e := jl(root / "eq/relax.json")) and KEY[c] in e:
                out[c][t] = dict(V=e[KEY[c]]["relaxdir"]["V_A3"], cellpar=e[KEY[c]]["relaxdir"]["cellpar"])
    return out


def elastic():
    src = {"dft": jl(ROOT / "Mechanics/analysis/elastic.json"), "pbe": jl(ROOT / "Mechanics/analysis/elastic_pbe.json"),
           **{t: jl(root / "Mechanics/analysis/elastic.json") for t, (_, root, _) in MLIPS.items()}}
    out = {c: {} for c in ORDER}
    for c in ORDER:
        for t, d in src.items():
            if d and KEY[c] in d:
                r = d[KEY[c]]
                out[c][t] = {k: r[k] for k in ("C_relaxed", "KH", "GH", "EH", "nuH", "KR", "KV", "GR", "GV")}
    return out


def kappa():
    out = {c: {} for c in ORDER}
    for c, (ds, fd, fm, (meth, cut), comps) in KAPPA.items():
        # PBE (Dec 10): the DFT file name, or the RAND-subset name when the PBE scan used it (Ta2O5: RAND=0:150)
        pf = AN / f"{ds}_pbe" / fd
        files = {"dft": AN / ds / fd, "pbe": pf if pf.exists() else AN / f"{ds}_pbe" / fm,
                 **{t: AN / f"{ds}{suf}" / fm for t, (_, _, suf) in MLIPS.items()}}
        for t, f in files.items():
            rows = jl(f)
            if not rows:
                continue
            est = [x for x in rows if x["method"] == meth and abs(x["cutoff"] - cut) < 1e-6]
            allk = np.array([x["kappa300_diag"] for x in rows])
            out[c][t] = dict(estimate=[est[0]["kappa300_diag"][i] for i in comps] if est else None,
                             lo=[float(allk[:, i].min()) for i in comps], hi=[float(allk[:, i].max()) for i in comps],
                             n_fits=len(rows), complete=bool(est))
    return out


def parity():
    """vs the paper's DFT reference (parity_forces.json: PBEsol, quartz PBE+D3) and vs PBE (parity_pbe.json)."""
    out = {}
    for t, (_, root, _) in MLIPS.items():
        p, q = jl(root / "analysis/parity_forces.json"), jl(root / "analysis/parity_pbe.json")
        r = {}
        if p:
            r["vs_dft"] = {ds: {g: {k: v[k] for k in ("n", "rel_err", "scale_fit", "rms_err_meV")}
                                for g, v in d.items() if isinstance(v, dict) and "rel_err" in v} for ds, d in p.items()}
        if q:
            r["vs_pbe"] = q
        out[t] = r
    return out


def qha():
    out = {}
    for t, (lab, root, _) in MLIPS.items():
        s = jl(root / "analysis/qha_summary.json")
        if s:
            out.setdefault("dft", s["DFT"])
            out[t] = s.get("MatterSim" if t == "ms" else t)
    return out


def bench():
    out = {}
    for t, spec in BENCH.items():
        for nt in (24, 6):
            b = jl(ROOT / f"MLIP_1to1/benchmark/bench_{spec}_t{nt}.json")
            if b and b.get("set", "crystal") == "crystal":
                out.setdefault(t, {})[nt] = dict(peak_rss_GB=b["peak_rss_GB"],
                                                 **{k: dict(nat=v["nat"], s=v["median_s"], us_atom=v["us_per_atom"])
                                                    for k, v in b["results"].items()})
    return out


def main():
    res = dict(structure=structure(), elastic=elastic(), kappa=kappa(), parity=parity(), qha=qha(), bench=bench(),
               phon=jl(ROOT / "PBE_ref/phon/summary.json"), labels=LABEL)
    OUTD.mkdir(parents=True, exist_ok=True)
    (OUTD / "compare_all.json").write_text(json.dumps(res, indent=1, default=float))
    hdr = lambda: " " * 17 + " ".join(f"{LABEL[t][:10]:>10s}" for t in COLS)
    cell = lambda d, t, f: f"{f(d[t]):10.2f}" if t in d else " " * 9 + "-"

    print("== volume (A^3) and dV vs PBE (%)\n" + hdr())
    for c in ORDER:
        d = res["structure"][c]
        print(f"  {c:14s} " + " ".join(cell(d, t, lambda r: r["V"]) for t in COLS))
        if "pbe" in d:
            print(f"  {'  dV/V_PBE %':14s} " + " ".join(cell(d, t, lambda r: 100 * (r["V"] / d["pbe"]["V"] - 1)) for t in COLS))
    for q, f in (("K_VRH", lambda r: r["KH"]), ("G_VRH", lambda r: r["GH"])):
        print(f"== elastic {q} (GPa)\n" + hdr())
        for c in ORDER:
            print(f"  {c:14s} " + " ".join(cell(res["elastic"][c], t, f) for t in COLS))
    print("== kappa(300 K), Table III estimate (W/mK); '*' = scan incomplete")
    for c in ORDER:
        for i, comp in enumerate(COMP[c]):
            d = res["kappa"][c]
            row = []
            for t in COLS:
                if t in d and d[t]["estimate"]:
                    row.append(f"{d[t]['estimate'][i]:10.2f}")
                elif t in d:
                    row.append(f"{'*':>10s}")
                else:
                    row.append(" " * 9 + "-")
            print(f"  {c + ' ' + comp:14s} " + " ".join(row))
    print("== force parity, random 0.04 A: rel. error vs DFT ref / vs PBE (pbex: same configurations)")
    for t, r in res["parity"].items():
        for ds, d in r.get("vs_dft", {}).items():
            g = d.get("random 0.04 A") or d.get("harmonic 0.02 A")
            line = f"  {LABEL[t][:12]:12s} {ds:18s} vs DFT {g['rel_err']:.3f} (scale {g['scale_fit']:.3f})"
            for v in ("pbex", "pbe"):
                pv = r.get("vs_pbe", {}).get(f"{ds}_{v}", {})
                gg = pv.get("random 0.04 A") or pv.get("harmonic 0.02 A")
                if gg:
                    line += f" | {v}: vs PBE {gg['mlip_vs_pbe']['rel_err']:.3f} (scale {gg['mlip_vs_pbe']['scale_fit']:.3f})"
            print(line)
    if res["bench"]:
        print("== CPU time per energy+forces+stress call (s), 24 threads, crystal set")
        keys = list(next(iter(res["bench"].values()))[24].keys() - {"peak_rss_GB"}) if 24 in next(iter(res["bench"].values())) else []
        for t, b in res["bench"].items():
            if 24 in b:
                print(f"  {LABEL[t][:12]:12s} " + " ".join(f"{k} {b[24][k]['s']:.2f}" for k in sorted(keys)) + f"  RSS {b[24]['peak_rss_GB']:.1f} GB")
    print(f"\nwrote {OUTD / 'compare_all.json'}")


if __name__ == "__main__":
    main()
