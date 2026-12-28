"""Overlap of the linewidth bands of adjacent branches (Dec 24), for the paragraph after Fig. fig:linewidth.

Gamma = full linewidth (inverse lifetime) as in Eqs. (kp)-(kc) = 2 x the 'gamma' of the anphon .kappa.h5 files
(tau = 1/(2 gamma)) = the 'linewidth' of the .selfenergy.h5 files. At each wave vector the branches are sorted by
frequency; a pair of adjacent, non-degenerate branches (d omega > 0.1 cm^-1) overlaps when
d omega < (Gamma_j + Gamma_j+1)/2. Linewidths are first averaged over degenerate blocks (|d omega| < 1e-2 cm^-1).

path: DFT reference along the dispersion path of Fig. fig:linewidth (figs.load_linewidths), every point weight 1.
mesh: every method on the meshes of Fig. fig:coherent (the T-scan runs, 50-1000 K), irreducible points expanded to
      the full mesh with equiv_knum; Gamma acoustic modes (omega < 1e-3 cm^-1) left out. Mode-by-mode ratios to a comparison method
      pair the j-th branch (in frequency order) at the same wave vector.
kp_split_densest_300: on the densest meshes (figs.CUM_RUNS) at 300 K, kappa_P of each potential relative to PBE
      (PBE+D3 for quartz) = harmonic factor (own frequencies, velocities, heat capacities with the PBE linewidths
      paired by branch order) x linewidth factor; reproduces the kappa_peierls of the files.
fc3swap: runs with PBE fc2 and the cubic constants of each potential (Anharmonic/coherent/fc3swap), see swap_stats.
usage: python3 lw_overlap.py   -> figures/lw_overlap_data.json"""
import glob
import json
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

ROOT = Path(__file__).resolve().parents[1] / "data"     # repository layout: data/ mirrors the original tree
REPO = Path(__file__).resolve().parents[1]
C = ROOT / "Anharmonic/coherent"
OUT = REPO / "figures"
METHODS = ["ref", "pbe", "ms", "mace", "7net", "orb"]
MESH = {  # runs of share_vs_T (figs.py); {m} = "" (reference) or _pbe, _ms, ...; {r} = "" (ref) or "_r0-150"
    "quartz": "v2_kc2T/SiO2_quartz_lf{m}/ols_c5_r0-300_q13x13x12",
    "GeO2": "v2_kc2T/GeO2_P42mnm_lf{m}/ols_c5.5_ffc2_q14x14x21",
    "anatase": "anatase_na0/TiO2_I41amd_lfk{m}/ols_c5_r0-90_ffc2_q17x17x17_na0",
    "Ta2O5": "v2/Ta2O5_C2c_lf{m}/ols_c4.5{r}_ffc2_q9x9x11",
}
TEMPS = (300.0, 1000.0)
KB, HBAR, C_CM, BOHR = 1.380649e-23, 1.054571817e-34, 2.99792458e10, 0.529177210903e-10
SPLIT = 400.0      # cm^-1, low / high frequency split used in the text


def degen_avg(w, g, tol=1e-2):
    """Average g[nk, nb, ...] over blocks of degenerate frequencies (w sorted along axis 1)."""
    g = g.copy()
    for i in range(w.shape[0]):
        j = 0
        while j < w.shape[1]:
            k = j + 1
            while k < w.shape[1] and w[i, k] - w[i, k - 1] < tol:
                k += 1
            if k - j > 1:
                g[i, j:k] = g[i, j:k].mean(0)
            j = k
    return g


def wquant(x, wt, q=0.5):
    o = np.argsort(x)
    c = np.cumsum(wt[o])
    return float(x[o][np.searchsorted(c, q * c[-1])])


def wmedian(x, wt):
    return wquant(x, wt, 0.5)


def pair_stats(w, G, wt):
    """w[nk, nb] sorted, G[nk, nb] full linewidths, wt[nk] weights -> dict of overlap statistics."""
    dw = np.diff(w, axis=1)
    gs = 0.5 * (G[:, 1:] + G[:, :-1])
    mid = 0.5 * (w[:, 1:] + w[:, :-1])
    ww = np.broadcast_to(wt[:, None], dw.shape)
    nd = (dw > 0.1) & (w[:, :-1] > 1e-3)
    ov = nd & (dw < gs)
    f = lambda m: float((ww * (ov & m)).sum() / (ww * (nd & m)).sum())
    return {"overlap": f(nd), "overlap_low": f(mid < SPLIT), "overlap_high": f(mid >= SPLIT),
            "median_spacing": wmedian(dw[nd], ww[nd])}


def run_file(tmpl, k):
    m = "" if k == "ref" else f"_{k}"
    r = "" if k == "ref" else "_r0-150"
    fs = glob.glob(str(C / tmpl.format(m=m, r=r) / "*.kappa.h5"))
    return fs[0] if fs else None


def load_mesh(case, k, tmpl=None, temps=TEMPS, raw=False, path=None):
    """Full-mesh frequencies [N, nb], full linewidths [N, nb, nT] (degenerate blocks averaged), weights, and with
    raw = True also the irreducible data for kappa_P (frequencies, half widths, velocity_diad, offsets, ...)."""
    fn = path if path is not None else run_file(tmpl or MESH[case], k)
    if fn is None:
        return None
    with h5py.File(fn, "r") as f:
        s = f["scattering/3ph"]
        w = s["frequencies"][()]
        nk, nb = w.shape
        Ts = f["metadata/temperatures"][()]
        g = s["gamma"][()].reshape(nk, nb, len(Ts))
        eo = s["equiv_offsets"][()]
        ek = s["equiv_knum"][()]
        it = [int(np.argmin(abs(Ts - T))) for T in temps]
        assert all(abs(Ts[i] - T) < 1e-6 for i, T in zip(it, temps))
        if raw:
            extra = dict(vd=s["velocity_diad"][()], V=f["metadata/PrimitiveCell/volume"][()] * BOHR ** 3,
                         kp_file=[float(np.trace(f["kappa/kappa_peierls"][i]) / 3) for i in it])
    G = 2 * degen_avg(w, g[:, :, it])
    # expand the irreducible points to the full mesh (equiv_knum = full-mesh index of every star member), so that
    # methods whose irreducible sets differ can be compared point by point; every full-mesh point has weight 1
    irr = np.repeat(np.arange(nk), np.diff(eo))
    full = np.empty(len(ek), int); full[ek] = irr
    assert sorted(ek) == list(range(len(ek)))
    if raw:
        return dict(w=w, G=G, eo=eo, ek=ek, full=full, **extra)
    return w[full], G[full], np.ones(len(ek)), ek


def kappa_p(d, G, T=300.0):
    """kappa_P (trace/3, W/mK) from irreducible data d (load_mesh raw) and full linewidths G[nk, nb] (kappa_modes)."""
    w = d["w"]
    N = d["vd"].shape[0]
    K = 0.0
    cv2 = [0.0, 0.0]
    for i in range(w.shape[0]):
        vv = np.trace(d["vd"][d["eo"][i]:d["eo"][i + 1]].sum(0), axis1=1, axis2=2) / 3
        for j in range(w.shape[1]):
            if w[i, j] < 1e-3 or G[i, j] <= 0:
                continue
            om = w[i, j] * 2 * np.pi * C_CM
            x = HBAR * om / (KB * T)
            cv = KB * x * x * np.exp(x) / np.expm1(x) ** 2
            K += cv * vv[j] / (G[i, j] * 2 * np.pi * C_CM) / (N * d["V"])
            cv2[0] += cv * vv[j]; cv2[1] += cv * (d["eo"][i + 1] - d["eo"][i])
    return K, cv2[0] / cv2[1]


def kp_split(case, cmp_k):
    """Densest meshes, 300 K: kappa_P of each potential relative to cmp_k, split into a harmonic factor (own
    frequencies, velocities and heat capacities with the linewidths of cmp_k, paired by branch order at the same
    wave vector) and a linewidth factor (the rest). Also the heat-capacity-weighted <v^2> ratio."""
    from figs import CUM_RUNS
    c = load_mesh(case, cmp_k, CUM_RUNS[case], (300.0,), raw=True)
    k0, v0 = kappa_p(c, c["G"][:, :, 0])
    assert abs(k0 / c["kp_file"][0] - 1) < 1e-3
    Gc_full = c["G"][c["full"], :, 0]
    out = {}
    for k in ("ms", "mace", "7net", "orb"):
        d = load_mesh(case, k, CUM_RUNS[case], (300.0,), raw=True)
        k1, v1 = kappa_p(d, d["G"][:, :, 0])
        assert abs(k1 / d["kp_file"][0] - 1) < 1e-3
        km, _ = kappa_p(d, Gc_full[d["ek"][d["eo"][:-1]]])
        wf = load_mesh(case, k, CUM_RUNS[case], (300.0,))
        wc = load_mesh(case, cmp_k, CUM_RUNS[case], (300.0,))
        out[k] = {"kP_ratio": k1 / k0, "harmonic": km / k0, "linewidth": k1 / km, "Cv2_ratio": v1 / v0,
                  "overlap_300": pair_stats(wf[0], wf[1][:, :, 0], wf[2])["overlap"],
                  "overlap_300_cmp": pair_stats(wc[0], wc[1][:, :, 0], wc[2])["overlap"]}
    from figs import CUM_RUNS as _R
    r = load_mesh(case, "ref", _R[case], (300.0,))
    out["ref_overlap_300"] = pair_stats(r[0], r[1][:, :, 0], r[2])["overlap"]
    return out


def mesh_stats(case, k, cmp_data=None):
    d = load_mesh(case, k)
    if d is None:
        return None
    w, G, wt, _ = d
    ac = w < 1e-3
    out = {"n_branches": int(w.shape[1]), "n_q_full_mesh": int(w.shape[0])}
    for n, T in enumerate(TEMPS):
        Gt = G[:, :, n]
        ww = np.broadcast_to(wt[:, None], w.shape)
        st = pair_stats(w, Gt, wt)
        st["median_Gamma"] = wmedian(Gt[~ac], ww[~ac])
        st["median_Gamma_low"] = wmedian(Gt[~ac & (w < SPLIT)], ww[~ac & (w < SPLIT)])
        st["median_Gamma_high"] = wmedian(Gt[~ac & (w >= SPLIT)], ww[~ac & (w >= SPLIT)])
        if cmp_data is not None:
            w0, G0, _, _ = cmp_data
            ok = ~ac & (w0 > 1e-3)
            lr = np.log(Gt[ok] / G0[:, :, n][ok])
            st["Gamma_ratio_median"] = float(np.exp(wmedian(lr, ww[ok])))
            st["Gamma_ratio_q25_q75"] = [float(np.exp(wquant(lr, ww[ok], q))) for q in (0.25, 0.75)]
            st["omega_ratio_median"] = float(wmedian(w[ok] / w0[ok], ww[ok]))
            # counterfactuals: own frequencies with the comparison linewidths, and the reverse
            st["overlap_own_omega_cmp_Gamma"] = pair_stats(w, G0[:, :, n], wt)["overlap"]
            st["overlap_cmp_omega_own_Gamma"] = pair_stats(w0, Gt, wt)["overlap"]
        out[f"{T:g}"] = st
    return out


def path_stats(case):
    from figs import load_linewidths
    segs, labs, ticks, T = load_linewidths(case)
    w = np.concatenate([s[1] for s in segs])
    lw = np.concatenate([s[2] for s in segs])
    o = np.argsort(w, axis=1)
    w = np.take_along_axis(w, o, 1)
    out = {"n_branches": int(w.shape[1]), "n_points": int(w.shape[0])}
    for n, t in enumerate(T):
        G = np.take_along_axis(lw[:, :, n], o, 1)
        wt = np.ones(w.shape[0])
        st = pair_stats(w, G, wt)
        m = w > 1e-3
        st["median_Gamma"] = float(np.median(G[m]))
        out[f"{t:g}"] = st
    return out

# ---------------------------------------------------------------- PBE fc2 + cubic constants of each potential (Dec 25)
DS = {"GeO2": "GeO2_P42mnm_lf", "Ta2O5": "Ta2O5_C2c_lf", "anatase": "TiO2_I41amd_lfk"}
SWAP_TSCAN = {"GeO2": "ols_c5.5_ffc2_q14x14x21", "Ta2O5": "ols_c4.5_r0-150_ffc2_q9x9x11",
              "anatase": "ols_c5_r0-90_ffc2_q17x17x17_na0"}
SWAP_DENSE = {"GeO2": "ols_c5.5_ffc2_q17x17x26", "Ta2O5": "ols_c4.5_r0-150_ffc2_q11x11x13",
              "anatase": "ols_c5_r0-90_ffc2_q17x17x17_na0"}


def swap_file(case, pot, name):
    d = C / "fc3swap" / f"{DS[case]}_pbefc2_{pot}fc3" / name
    fs = glob.glob(str(d / "*.kappa.h5"))
    if not fs or "Job finished" not in (d / "kappa.log").read_text():
        return None
    assert not glob.glob(str(d / "*.kc_elem")), f"run fc3swap/correct_kc2.py first ({d})"
    return fs[0]


def kappa_file(fn, T):
    """(kappa_P, kappa_C) trace/3 at T: the near-degenerate-pair corrected values of summary.json when the run has one
    (KAPPA_COHERENT = 2 runs, run_coherent2_kc2.py and fc3swap/correct_kc2.py), else the kappa group of the h5 file."""
    sj = Path(fn).parent / "summary.json"
    if sj.exists():
        d = json.loads(sj.read_text())
        r = d["T"][f"{T:g}"] if "T" in d else d
        assert "T" in d or abs(T - 300) < 1e-6
        return float(np.mean(r["kappa_P_corr"])), float(np.mean(r["kappa_C_corr"]))
    with h5py.File(fn, "r") as f:
        Ts = f["metadata/temperatures"][()]
        i = int(np.argmin(abs(Ts - T)))
        return float(np.trace(f["kappa/kappa_peierls"][i]) / 3), float(np.trace(f["kappa/kappa_coherent"][i]) / 3)


def swap_stats(case):
    """fc3swap runs (Anharmonic/coherent/fc3swap/run_fc3swap.py): everything PBE except the cubic constants.
    tscan: Gamma(swap)/Gamma(PBE) mode by mode (identical frequencies, exact pairing), Gamma(pot)/Gamma(swap) paired by
    branch order, band overlap and kappa_P, kappa_C of the swap relative to PBE, at 300 and 1000 K.
    dense (300 K): kappa_P(pot)/kappa_P(PBE) = [kappa_P(pot)/kappa_P(swap)] x [kappa_P(swap)/kappa_P(PBE)]."""
    from figs import CUM_RUNS
    out = {}
    for mesh, names, temps, pbe_tmpl in (("tscan", SWAP_TSCAN, TEMPS, MESH[case]), ("dense", SWAP_DENSE, (300.0,), CUM_RUNS[case])):
        fpbe = run_file(pbe_tmpl, "pbe")
        wp, Gp, wt, _ = load_mesh(case, "pbe", path=fpbe, temps=temps)
        ac = wp < 1e-3
        ww = np.broadcast_to(wt[:, None], wp.shape)
        for pot in ("ms", "mace", "7net", "orb"):
            fs = swap_file(case, pot, names[case])
            fpot = run_file(pbe_tmpl, pot)
            if fs is None or fpot is None:
                continue
            ws, Gs, _, _ = load_mesh(case, pot, path=fs, temps=temps)
            assert np.allclose(ws, wp, atol=1e-6), "swap frequencies differ from PBE"
            wq, Gq, _, _ = load_mesh(case, pot, path=fpot, temps=temps)
            r = {}
            for n, T in enumerate(temps):
                lr = np.log(Gs[:, :, n][~ac] / Gp[:, :, n][~ac])
                ok = ~ac & (wq > 1e-3)
                lq = np.log(Gq[:, :, n][ok] / Gs[:, :, n][ok])
                kp_s, kc_s = kappa_file(fs, T)
                kp_p, kc_p = kappa_file(fpbe, T)
                kp_q, kc_q = kappa_file(fpot, T)
                r[f"{T:g}"] = {
                    "Gamma_swap_over_pbe_median": float(np.exp(wmedian(lr, ww[~ac]))),
                    "Gamma_swap_over_pbe_q25_q75": [float(np.exp(wquant(lr, ww[~ac], q))) for q in (0.25, 0.75)],
                    "Gamma_pot_over_swap_median": float(np.exp(wmedian(lq, ww[ok]))),
                    "overlap_swap": pair_stats(ws, Gs[:, :, n], wt)["overlap"],
                    "overlap_pbe": pair_stats(wp, Gp[:, :, n], wt)["overlap"],
                    "overlap_pot": pair_stats(wq, Gq[:, :, n], wt)["overlap"],
                    "kP_swap_over_pbe": kp_s / kp_p, "kC_swap_over_pbe": kc_s / kc_p,
                    "kP_pot_over_swap": kp_q / kp_s, "kC_pot_over_swap": kc_q / kc_s,
                    "kP_pot_over_pbe": kp_q / kp_p, "kC_pot_over_pbe": kc_q / kc_p}
            out.setdefault(mesh, {})[pot] = r
    return out


def main():
    res = {}
    for case in MESH:
        cmp_k = "ref" if case == "quartz" else "pbe"      # the potentials are compared with PBE (PBE+D3 for quartz)
        cmp_data = load_mesh(case, cmp_k)
        res[case] = {"path_ref": path_stats(case), "compare_with": cmp_k, "mesh": {}}
        for k in METHODS:
            s = mesh_stats(case, k, cmp_data if k not in ("ref", cmp_k) else None)
            if s is not None:
                res[case]["mesh"][k] = s
        res[case]["kp_split_densest_300"] = kp_split(case, cmp_k)
        if case in DS:
            res[case]["fc3swap"] = swap_stats(case)
    (OUT / "lw_overlap_data.json").write_text(json.dumps(res, indent=1))
    for case, r in res.items():
        p = r["path_ref"]
        print(f"\n{case}  path ref: " + "  ".join(f"{T} K ov {p[T]['overlap']:.3f} medG {p[T]['median_Gamma']:.2f}"
                                                  for T in ("300", "1000")) + f"  sp {p['300']['median_spacing']:.1f}")
        for k, s in r["mesh"].items():
            a, b = s["300"], s["1000"]
            line = (f"  {k:5s} ov300 {a['overlap']:.3f} (lo {a['overlap_low']:.3f} hi {a['overlap_high']:.3f}) "
                    f"ov1000 {b['overlap']:.3f}  medG300 {a['median_Gamma']:.2f} (lo {a['median_Gamma_low']:.2f} "
                    f"hi {a['median_Gamma_high']:.2f}) medG1000 {b['median_Gamma']:.2f} sp {a['median_spacing']:.1f}")
            if "Gamma_ratio_median" in a:
                line += (f" | G/Gc {a['Gamma_ratio_median']:.2f} [{a['Gamma_ratio_q25_q75'][0]:.2f},"
                         f"{a['Gamma_ratio_q25_q75'][1]:.2f}] w/wc {a['omega_ratio_median']:.3f} "
                         f"ov(own w, cmp G) {a['overlap_own_omega_cmp_Gamma']:.3f} "
                         f"ov(cmp w, own G) {a['overlap_cmp_omega_own_Gamma']:.3f}")
            print(line)
        for k, v in r["kp_split_densest_300"].items():
            if isinstance(v, dict):
                print(f"  densest {k:5s} kP/cmp {v['kP_ratio']:.3f} = harm {v['harmonic']:.3f} x lw {v['linewidth']:.3f}"
                      f"  <Cv2>/cmp {v['Cv2_ratio']:.3f}  ov300 {v['overlap_300']:.3f} (cmp {v['overlap_300_cmp']:.3f})")
        for mesh, d in r.get("fc3swap", {}).items():
            for k, v in d.items():
                for T, a in v.items():
                    print(f"  swap {mesh:5s} {k:5s} {T:>4s} K: G_swap/G_pbe {a['Gamma_swap_over_pbe_median']:.3f} "
                          f"[{a['Gamma_swap_over_pbe_q25_q75'][0]:.2f},{a['Gamma_swap_over_pbe_q25_q75'][1]:.2f}] "
                          f"G_pot/G_swap {a['Gamma_pot_over_swap_median']:.3f} | ov pbe {a['overlap_pbe']:.3f} swap "
                          f"{a['overlap_swap']:.3f} pot {a['overlap_pot']:.3f} | kP swap/pbe {a['kP_swap_over_pbe']:.3f} "
                          f"pot/swap {a['kP_pot_over_swap']:.3f} | kC swap/pbe {a['kC_swap_over_pbe']:.3f} "
                          f"pot/swap {a['kC_pot_over_swap']:.3f} pot/pbe {a['kC_pot_over_pbe']:.3f}")


if __name__ == "__main__":
    main()
