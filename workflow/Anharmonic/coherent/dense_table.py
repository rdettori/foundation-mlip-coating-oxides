"""Dec 3 (user decision): the paper's kappa table on the densest q-meshes.

Central values: corrected kappa_P and kappa_C (near-degenerate-pair correction, run_coherent2_kc2.py) of the production
fit at 300 K on the densest mesh of each crystal: quartz 16x16x15, GeO2 17x17x26, Ta2O5 11x11x13 (third-mesh runs,
NONANALYTIC = 3, results_v2_kc2.json) and anatase 17x17x17 without the nonanalytic correction (NONANALYTIC = 0,
results_anatase_na0.json; user decision Dec 9, replacing NONANALYTIC = 2 of Dec 3, see diag_nac/README.md).
Fit uncertainty: min-max of kappa_P over the Table III fit scan (cutoffs x OLS/elastic net), relative to the scan's
own estimate, applied to the dense-mesh kappa_P. Quartz, GeO2, Ta2O5: the Table III scans (MLIP_1to1/analysis/
compare_all.json, production meshes). Anatase: the 8 fits rerun on 17x17x17 with NONANALYTIC = 0 (also gives a
kappa_C range). Missing models or meshes are left out; rerun when they exist.

usage: python3 dense_table.py   -> coherent/dense_table.json, table on stdout
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODELS = ["dft", "pbe", "ms", "mace", "7net", "orb"]
LABEL = {"dft": "DFT (PBEsol; quartz PBE+D3)", "pbe": "PBE", "ms": "MatterSim", "mace": "MACE", "7net": "SevenNet",
         "orb": "Orb"}
# material: (tag of the densest-mesh run per model kind, components, component labels)
DENSE = {"quartz": ({"dft": "ols_c5_r0-300_q16x16x15", "*": "ols_c5_r0-300_q16x16x15"}, (0, 2), ("perp c", "par c")),
         "GeO2": ({"dft": "ols_c5.5_ffc2_q17x17x26", "*": "ols_c5.5_ffc2_q17x17x26"}, (0, 2), ("perp c", "par c")),
         "Ta2O5": ({"dft": "ols_c4.5_ffc2_q11x11x13", "pbe": "ols_c4.5_r0-150_ffc2_q11x11x13",
                    "*": "ols_c4.5_r0-150_ffc2_q11x11x13"}, (0, 1, 2), ("b", "a", "c*")),
         "anatase": (None, (0, 2), ("perp c", "par c"))}
NA2_PROD = "ols_c5_r0-90_ffc2_q9x9x9"
ANATASE_FN, ANATASE_NA = "results_anatase_na0.json", 0     # Dec 9; Dec 3 used results_anatase_na2.json, 2


def main():
    kc2 = json.loads((HERE / "results_v2_kc2.json").read_text())
    na2 = json.loads((HERE / ANATASE_FN).read_text()) if (HERE / ANATASE_FN).exists() else {}
    scan = json.loads((ROOT / "MLIP_1to1/analysis/compare_all.json").read_text())["kappa"]
    out = {}
    for mat, (tags, comps, labs) in DENSE.items():
        for m in MODELS:
            if mat == "anatase":
                r = na2.get(m, {})
                if "kc2" not in r:
                    continue
                P, C = np.array(r["kc2"]["kappa_P_corr"]), np.array(r["kc2"]["kappa_C_corr"])
                fits = {k: v for k, v in r.items() if k != "kc2"}
                if NA2_PROD not in fits:
                    continue
                kp = np.array([np.diag(np.array(v["kappa_P"]["300"])) for v in fits.values()])
                kc = np.array([np.diag(np.array(v["kappa_C"]["300"])) for v in fits.values()])
                est = np.diag(np.array(fits[NA2_PROD]["kappa_P"]["300"]))
                lo, hi = kp.min(0) / est, kp.max(0) / est
                extra = dict(n_fits=len(fits), mesh="17 17 17", nonanalytic=ANATASE_NA,
                             kappa_C_fit_range=[[float(kc[:, i].min()), float(kc[:, i].max())] for i in comps])
            else:
                tag = tags.get(m, tags["*"])
                r = kc2.get(mat, {}).get(m, {}).get(tag)
                s = scan.get(mat, {}).get(m)
                if r is None or s is None or not s.get("estimate"):
                    continue
                P, C = np.array(r["kappa_P_corr"]), np.array(r["kappa_C_corr"])
                est = np.array(s["estimate"])            # compare_all lists only the components in comps
                lo, hi = np.ones(3), np.ones(3)
                lo[list(comps)], hi[list(comps)] = np.array(s["lo"]) / est, np.array(s["hi"]) / est
                extra = dict(n_fits=s["n_fits"], mesh=r["mesh"], nonanalytic=3)
            out.setdefault(mat, {})[m] = dict(
                components=list(labs),
                kappa_P=[float(P[i]) for i in comps], kappa_C=[float(C[i]) for i in comps],
                kappa_P_fit_range=[[float(P[i] * lo[i]), float(P[i] * hi[i])] for i in comps],
                total=[float(P[i] + C[i]) for i in comps], share_C=[float(C[i] / (P[i] + C[i])) for i in comps],
                **extra)
    (HERE / "dense_table.json").write_text(json.dumps(out, indent=1))
    for mat, d in out.items():
        labs = DENSE[mat][2]
        ref = d.get("dft")
        print(f"\n{mat} ({' / '.join(labs)}), 300 K, W/mK")
        print("| model | mesh | kappa_P | fit range | kappa_C | kappa_C / total | total / DFT total |")
        print("|---|---|---|---|---|---|---|")
        for m in MODELS:
            if m not in d:
                continue
            x = d[m]
            f = lambda v, n=2: " / ".join(f"{a:.{n}f}" for a in v)
            rng = " / ".join(f"{a:.2f}–{b:.2f}" for a, b in x["kappa_P_fit_range"])
            rel = " / ".join(f"{t / r:.2f}" for t, r in zip(x["total"], ref["total"])) if ref else "–"
            mesh = x["mesh"].replace(" ", "×") + {0: " (no NAC)", 2: " (NAC 2)"}.get(x["nonanalytic"], "")
            print(f"| {LABEL[m]} | {mesh} | {f(x['kappa_P'])} | {rng} | {f(x['kappa_C'], 3)} | "
                  f"{' / '.join(f'{100 * s:.1f} %' for s in x['share_C'])} | {rel} |")


if __name__ == "__main__":
    main()
