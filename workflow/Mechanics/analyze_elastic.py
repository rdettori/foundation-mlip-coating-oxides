"""Analysis of items A and B (Mechanics/run_mech.py).

B: C_ij = d sigma_i / d e_j from the relaxed-ion stresses (linear least squares over -1, -0.5, 0, +0.5, +1 %;
   central differences at 0.5 % and 1 % reported as a linearity check), and the clamped-ion tensor from the first
   ionic step. Physical stress (tensile positive, GPa) = -0.1 x VASP 'in kB' (XX YY ZZ XY YZ ZX), reordered to Voigt
   (xx yy zz yz xz xy). Then symmetry check |C - C^T|, Born stability (eigenvalues), compliance, Voigt/Reuss/Hill
   moduli, Young's modulus by direction (1/S11 etc., extrema over the sphere), Poisson ratios. GeO2: comparison with
   VASP IBRION = 6.
A: GeO2 E(V): 3rd-order Birch-Murnaghan and Vinet fits of E0(V) over the full range and over +/-4 %, and P(V) fits
   of the pressures of the same relaxations.
"""
import re
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
NAMES = ["SiO2_quartz", "GeO2_P42mnm", "TiO2_I41amd", "Ta2O5_C2c"]
V2V = [0, 1, 2, 4, 5, 3]          # VASP (XX YY ZZ XY YZ ZX) -> Voigt (xx yy zz yz xz xy)
EVA3_GPA = 160.21766208


def voigt_gpa(kb):
    s = -0.1 * np.asarray(kb, float)
    return s[V2V]


def load(name, here=None):
    d = (here or HERE) / "elastic" / name
    ref = json.loads((d / "ref" / "result.json").read_text())
    pts = {}
    for f in d.glob("e[1-6]_*/result.json"):
        if f.parent.name.endswith("_isym0"):
            continue
        r = json.loads(f.read_text())
        pts[(r["j"], r["delta"])] = (voigt_gpa(r["stress_kB_vasp"]), voigt_gpa(r["clamped_stress_kB_vasp"]))
    return ref, pts


def tensor(ref, pts, which):
    s0 = voigt_gpa(ref["stress_kB_vasp"] if which == 0 else ref["clamped_stress_kB_vasp"])
    C, Cc5, Cc10, npts = np.zeros((6, 6)), np.full((6, 6), np.nan), np.full((6, 6), np.nan), np.zeros(6, int)
    for j in range(6):
        x, y = [0.0], [s0]
        for dl in (-0.01, -0.005, 0.005, 0.01):
            if (j, dl) in pts:
                x.append(dl); y.append(pts[(j, dl)][which])
        x, y = np.array(x), np.array(y); npts[j] = len(x)
        C[:, j] = np.polyfit(x, y, 1)[0] if len(x) > 2 else (y[1:] - y[0]) / x[1:]
        for dl, arr in ((0.005, Cc5), (0.01, Cc10)):
            if (j, dl) in pts and (j, -dl) in pts:
                arr[:, j] = (pts[(j, dl)][which] - pts[(j, -dl)][which]) / (2 * dl)
    return C, Cc5, Cc10, npts, s0


def s4(S):
    """compliance S_IJ (Voigt) -> S_ijkl"""
    idx = {(0, 0): 0, (1, 1): 1, (2, 2): 2, (1, 2): 3, (2, 1): 3, (0, 2): 4, (2, 0): 4, (0, 1): 5, (1, 0): 5}
    T = np.zeros((3, 3, 3, 3))
    for i in range(3):
        for j in range(3):
            for k in range(3):
                for l in range(3):
                    I, J = idx[(i, j)], idx[(k, l)]
                    T[i, j, k, l] = S[I, J] * (1 if I < 3 else 0.5) * (1 if J < 3 else 0.5)
    return T


def moduli(C):
    S = np.linalg.inv(C)
    KV = (C[0, 0] + C[1, 1] + C[2, 2] + 2 * (C[0, 1] + C[0, 2] + C[1, 2])) / 9
    GV = (C[0, 0] + C[1, 1] + C[2, 2] - (C[0, 1] + C[0, 2] + C[1, 2]) + 3 * (C[3, 3] + C[4, 4] + C[5, 5])) / 15
    KR = 1 / (S[0, 0] + S[1, 1] + S[2, 2] + 2 * (S[0, 1] + S[0, 2] + S[1, 2]))
    GR = 15 / (4 * (S[0, 0] + S[1, 1] + S[2, 2]) - 4 * (S[0, 1] + S[0, 2] + S[1, 2]) + 3 * (S[3, 3] + S[4, 4] + S[5, 5]))
    KH, GH = (KV + KR) / 2, (GV + GR) / 2
    EH = 9 * KH * GH / (3 * KH + GH); nuH = (3 * KH - 2 * GH) / (2 * (3 * KH + GH))
    T = s4(S)
    rng = np.random.default_rng(0); n = rng.normal(size=(20000, 3)); n /= np.linalg.norm(n, axis=1)[:, None]
    En = 1 / np.einsum("ni,nj,nk,nl,ijkl->n", n, n, n, n, T)
    return dict(S=S, KV=KV, GV=GV, KR=KR, GR=GR, KH=KH, GH=GH, EH=EH, nuH=nuH,
                E_xyz=[1 / S[0, 0], 1 / S[1, 1], 1 / S[2, 2]], E_min=En.min(), E_max=En.max(),
                n_Emin=n[En.argmin()], n_Emax=n[En.argmax()],
                nu=dict(xy=-S[0, 1] / S[0, 0], xz=-S[0, 2] / S[0, 0], zx=-S[0, 2] / S[2, 2]))


def ibrion6(d):
    t = (d / "OUTCAR").read_text().splitlines()
    out = {}
    for key in ("SYMMETRIZED ELASTIC MODULI", "ELASTIC MODULI CONTR FROM IONIC RELAXATION", "TOTAL ELASTIC MODULI"):
        i = max(k for k, l in enumerate(t) if key in l)
        M = np.array([[float(x) for x in t[i + 3 + r].split()[1:7]] for r in range(6)]) / 10   # kBar -> GPa
        out[key] = M[np.ix_(V2V, V2V)]
    return out


def eos(here=None):
    rows = []
    for f in sorted(((here or HERE) / "eos/GeO2_P42mnm").glob("v*/relax.json")):
        r = json.loads(f.read_text()); rows.append((r["V_A3"], r["E0_eV"], r["pressure_kB"] / 10, r["s"]))
    V, E, P, s = map(np.array, zip(*sorted(rows)))
    nfu = 2

    def bm3(p, V):
        E0, V0, B0, Bp = p; x = (V0 / V) ** (2 / 3)
        return E0 + 9 * V0 * B0 / 16 * ((x - 1) ** 3 * Bp + (x - 1) ** 2 * (6 - 4 * x))

    def vinet(p, V):
        E0, V0, B0, Bp = p; x = (V / V0) ** (1 / 3); eta = 1.5 * (Bp - 1)
        return E0 + 2 * B0 * V0 / (Bp - 1) ** 2 * (2 - (5 + 3 * Bp * (x - 1) - 3 * x) * np.exp(-eta * (x - 1)))

    def p_bm3(p, V):
        V0, B0, Bp = p; x = (V0 / V) ** (1 / 3)
        return 1.5 * B0 * (x ** 7 - x ** 5) * (1 + 0.75 * (Bp - 4) * (x ** 2 - 1))

    from scipy.optimize import least_squares
    out = {}
    for lab, m in (("full 0.92-1.08", np.ones_like(V, bool)), ("+/-4% 0.96-1.04", np.abs(s - 1) < 0.041)):
        for fn, f in (("BM3", bm3), ("Vinet", vinet)):
            p0 = [E[m].min(), V[np.argmin(E)], 1.3, 4.5]
            r = least_squares(lambda p: f(p, V[m]) - E[m], p0)
            out[f"E(V) {fn} {lab}"] = dict(V0=r.x[1], B0_GPa=r.x[2] * EVA3_GPA, Bp=r.x[3],
                                           rms_meV=1000 * np.sqrt(np.mean(r.fun ** 2)), n=int(m.sum()))
        r = least_squares(lambda p: p_bm3(p, V[m]) - P[m], [V[np.argmin(np.abs(P))], 230, 4.5])
        out[f"P(V) BM3 {lab}"] = dict(V0=r.x[0], B0_GPa=r.x[1], Bp=r.x[2], rms_GPa=np.sqrt(np.mean(r.fun ** 2)), n=int(m.sum()))
    return out, dict(V=V.tolist(), E=E.tolist(), P_GPa=P.tolist(), s=s.tolist())


def fmt(M):
    return "\n".join("      " + " ".join(f"{x:8.1f}" for x in row) for row in M)


def main(names=None, here=None, out=None, extras=True):
    """Defaults: the DFT (PBEsol) sets of this directory -> analysis/elastic.json. Dec 1: other sets through
    analyze_elastic_set.py (names, tree, output; extras=False skips the GeO2 IBRION=6 and E(V) parts)."""
    names, here = names or NAMES, here or HERE
    out = out or here / "analysis/elastic.json"
    res = {}
    for name in names:
        ref, pts = load(name, here)
        C, C5, C10, npts, s0 = tensor(ref, pts, 0)
        Cc, _, _, _, _ = tensor(ref, pts, 1)
        asym = np.abs(C - C.T).max() / 2
        Cs = (C + C.T) / 2; Ccs = (Cc + Cc.T) / 2
        ev = np.linalg.eigvalsh(Cs)
        m = moduli(Cs)
        res[name] = dict(C_relaxed=Cs.tolist(), C_clamped=Ccs.tolist(), asym_GPa=asym, eig_min=float(ev.min()),
                         residual_stress_GPa=s0.tolist(), points_per_strain=npts.tolist(),
                         lin_check_max_GPa=float(np.nanmax(np.abs(C5 - C10))) if np.isfinite(C5 - C10).any() else None,
                         **{k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in m.items() if k != "S"})
        print(f"\n=== {name}: points per strain {npts.tolist()}, residual stress at e=0 {np.round(s0, 2).tolist()} GPa")
        print(f"  relaxed-ion C (GPa), max |C-C^T|/2 = {asym:.2f}, min eigenvalue {ev.min():.1f}:\n{fmt(Cs)}")
        print(f"  clamped-ion C (GPa):\n{fmt(Ccs)}")
        print(f"  linearity: max |C(0.5%) - C(1%)| = {res[name]['lin_check_max_GPa']} GPa")
        print(f"  K_VRH {m['KH']:.1f} (V {m['KV']:.1f}, R {m['KR']:.1f}), G_VRH {m['GH']:.1f} (V {m['GV']:.1f}, R {m['GR']:.1f}),"
              f" E_VRH {m['EH']:.1f}, nu_VRH {m['nuH']:.3f} GPa")
        print(f"  E along x,y,z {np.round(m['E_xyz'], 1).tolist()}; E min {m['E_min']:.1f} along {np.round(m['n_Emin'], 2).tolist()},"
              f" max {m['E_max']:.1f} along {np.round(m['n_Emax'], 2).tolist()}")
    g = here / "elastic/GeO2_P42mnm/ibrion6"
    if extras and (g / "OUTCAR").exists():
        ib = ibrion6(g)
        Ct = (ib["TOTAL ELASTIC MODULI"] + ib["TOTAL ELASTIC MODULI"].T) / 2
        print(f"\n=== GeO2 IBRION=6 relaxed-ion (GPa):\n{fmt(Ct)}\n  clamped (symmetrized):\n{fmt(ib['SYMMETRIZED ELASTIC MODULI'])}")
        print(f"  max |stress-strain - IBRION6| relaxed: {np.abs(Ct - np.array(res['GeO2_P42mnm']['C_relaxed'])).max():.1f} GPa")
        res["GeO2_ibrion6"] = {k: v.tolist() for k, v in ib.items()}
    if extras and any((here / "eos/GeO2_P42mnm").glob("v*/relax.json")):
        e, data = eos(here)
        print("\n=== GeO2 E(V) (A)")
        for k, v in e.items():
            print(f"  {k:24s}: " + ", ".join(f"{a} {b:.4g}" for a, b in v.items()))
        res["GeO2_eos"] = dict(fits=e, data=data)
    Path(out).parent.mkdir(exist_ok=True)
    Path(out).write_text(json.dumps(res, indent=1, default=float))
    return res


if __name__ == "__main__":
    main()
