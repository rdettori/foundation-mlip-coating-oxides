"""Fig. 1 (Dec 23, user request): polyhedral views of the four DFT reference crystals (conventional cells of the
force-constant data sets, Anharmonic/<set>/conventional.vasp). Orthographic projection drawn with matplotlib:
cation-O coordination polyhedra (faces from the convex hull of the O neighbours) and O atoms, depth-sorted
(painter's algorithm, cell edges included), polyhedra partly transparent (Dec 28 review). usage: python3 fig_structures.py"""
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle
from scipy.spatial import ConvexHull
from ase.io import read
from ase.neighborlist import neighbor_list

ROOT = Path(__file__).resolve().parents[1] / "data"     # repository layout: data/ mirrors the original tree
REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "figures"
sys.path.insert(0, str(REPO / "scripts"))
from style import LABEL, COL2  # noqa: E402

# case: (data set, cation, M-O cutoff (A), repetition, view direction (Cartesian), up vector, panel title note)
CASES = [   # crop: half-width and half-height (A) of the window around the centre of the repeated cell, or None
    ("quartz", "SiO2_quartz_lf", "Si", 2.0, (4, 4, 1), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0), (6.2, 6.2), "SiO$_4$ tetrahedra, view along $c$"),
    ("GeO2", "GeO2_P42mnm_lf", "Ge", 2.2, (3, 3, 2), (0.22, 0.12, 1.0), (1.0, 0.0, 0.0), (6.0, 6.0), "GeO$_6$ octahedra, view near $c$"),
    ("anatase", "TiO2_I41amd_lfk", "Ti", 2.2, (2, 1, 1), (0.05, 1.0, 0.08), (0.0, 0.0, 1.0), None, "TiO$_6$ octahedra, view along $b$"),
    ("Ta2O5", "Ta2O5_C2c_lf", "Ta", 2.35, (1, 1, 2), (1.0, 0.04, 0.06), (0.0, 1.0, 0.0), None, "TaO$_6$ octahedra, view along $b$"),
]
FACE = {"Si": "#4f8fd6", "Ge": "#8f6bc4", "Ti": "#5fb3a1", "Ta": "#d9a441"}
O_COL = "#d1453b"
FACE_ALPHA = 0.6      # polyhedra partly transparent (Dec 28 review)
NSEG = 24             # pieces per cell edge in the depth sort


def basis(view, up):
    z = np.array(view, float); z /= np.linalg.norm(z)
    x = np.array(up, float); x -= x.dot(z) * z; x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.array([x, y, z])          # rows: screen x, screen y, depth (towards the viewer)


def draw(ax, setname, cation, rcut, rep, view, up, crop=None):
    a = read(ROOT / "Anharmonic" / setname / "conventional.vasp") * rep
    i, j, D = neighbor_list("ijD", a, {(cation, "O"): rcut})
    sym = np.array(a.get_chemical_symbols())
    R = basis(view, up)
    items = []                                           # (depth, kind, data)
    o_pos = []
    centre = (a.cell.sum(0) / 2) @ R.T
    for c in np.where(sym == cation)[0]:
        if crop is not None:
            dxy = (a.positions[c] @ R.T - centre)[:2]
            if abs(dxy[0]) > crop[0] or abs(dxy[1]) > crop[1]:
                continue
        m = (i == c) & (sym[j] == "O")
        verts = a.positions[c] + D[m]
        if len(verts) < 4:
            continue
        hull = ConvexHull(verts)
        for simplex in hull.simplices:
            P = verts[simplex] @ R.T
            n = np.cross(P[1] - P[0], P[2] - P[0])
            items.append((P[:, 2].mean(), "face", (P[:, :2], abs(n[2]) / np.linalg.norm(n), FACE[cation])))
        o_pos.extend(verts)
    o_pos = np.unique(np.round(np.array(o_pos), 3), axis=0) @ R.T
    for p in o_pos:
        items.append((p[2], "atom", p[:2]))
    # cell outline (one conventional cell), cut into short pieces that enter the depth sort with faces and atoms,
    # so that the cell is drawn in 3D: in front of what lies behind it, behind what lies in front (Dec 28 review)
    cell = read(ROOT / "Anharmonic" / setname / "conventional.vasp").cell
    corners = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)]) @ cell
    shift = np.round(np.linalg.solve(cell.T, a.cell.sum(0) / 2 - cell.sum(0) / 2))   # cell nearest the centre
    corners = corners + shift @ cell
    for p in range(8):
        for q in range(p + 1, 8):
            if bin(p ^ q).count("1") == 1:
                t = np.linspace(0.0, 1.0, NSEG + 1)[:, None]
                pts = (corners[p] + t * (corners[q] - corners[p])) @ R.T
                for k in range(NSEG):
                    items.append((pts[k:k + 2, 2].mean(), "edge", pts[k:k + 2, :2]))
    # painter's algorithm: every artist has the same zorder, so matplotlib keeps the insertion (depth) order
    for _, kind, d in sorted(items, key=lambda t: t[0]):
        if kind == "face":
            xy, shade, col = d
            rgb = np.array(plt.matplotlib.colors.to_rgb(col)) * (0.62 + 0.38 * shade)
            ax.add_patch(Polygon(xy, closed=True, facecolor=np.clip(rgb, 0, 1), edgecolor="#3a3a3a", lw=0.25,
                                 alpha=FACE_ALPHA, zorder=2))
        elif kind == "atom":
            ax.add_patch(Circle(d, 0.32, facecolor=O_COL, edgecolor="#5a1a16", lw=0.3, zorder=2))
        else:
            ax.plot(d[:, 0], d[:, 1], color="black", lw=0.8, solid_capstyle="round", zorder=2)
    allxy = np.vstack([o_pos[:, :2], (corners @ R.T)[:, :2]])
    lo, hi = allxy.min(0) - 0.6, allxy.max(0) + 0.6
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1])
    ax.set_aspect("equal", adjustable="datalim"); ax.axis("off")


def main():
    fig, axs = plt.subplots(1, 4, figsize=(COL2, 2.1), gridspec_kw=dict(wspace=0.08))
    for n, (ax, (case, setname, cat, rc, rep, view, up, crop, note)) in enumerate(zip(axs, CASES)):
        draw(ax, setname, cat, rc, rep, view, up, crop)
        ax.set_title(f"({'abcd'[n]}) " + LABEL[case], fontsize=7.5, pad=2)
        ax.text(0.5, -0.04, note, transform=ax.transAxes, ha="center", va="top", fontsize=6.3)
    fig.savefig(OUT / "fig1_structures.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig1_structures.png", dpi=250, bbox_inches="tight")


if __name__ == "__main__":
    main()
