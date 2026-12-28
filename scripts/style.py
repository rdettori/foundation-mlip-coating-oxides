"""Shared figure style for the ET_Coatings paper (Physical Review-like, vector PDF)."""
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt

COL1, COL2 = 3.375, 7.0          # PR single / double column width (in)
# categorical identity (validated: normal-vision dE >= 21.8, CVD dE >= 9.2 all pairs, OKLab x100)
C = {"quartz": "#2a78d6", "GeO2": "#eb6834", "anatase": "#1baf7a", "Ta2O5": "#52514e"}
LABEL = {"quartz": r"$\alpha$-SiO$_2$", "GeO2": r"r-GeO$_2$", "anatase": r"a-TiO$_2$",
         "Ta2O5": r"Ta$_2$O$_5$ ($C2/c$)"}
LONG = {"quartz": r"$\alpha$-quartz SiO$_2$", "GeO2": r"rutile GeO$_2$", "anatase": r"anatase TiO$_2$",
        "Ta2O5": r"Ta$_2$O$_5$ ($C2/c$)"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
ORDER = ["quartz", "GeO2", "anatase", "Ta2O5"]

mpl.rcParams.update({
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8,
    "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "legend.frameon": False, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "axes.edgecolor": INK, "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "lines.linewidth": 1.2, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "pdf.fonttype": 42, "figure.dpi": 150,
})


def panel_label(ax, s, x=0.02, y=0.97, **kw):
    ax.text(x, y, f"({s})", transform=ax.transAxes, ha="left", va="top", fontsize=8, fontweight="bold", **kw)


def save(fig, name):
    from pathlib import Path
    out = Path(__file__).resolve().parents[1] / "figures"
    fig.savefig(out / f"{name}.pdf"); fig.savefig(out / f"{name}.png", dpi=200)
    plt.close(fig)
