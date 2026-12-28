"""Band-file helpers (pretty labels, branch splitting) used by figs.py."""
import numpy as np
from pathlib import Path
import re


def pretty(l):
    if l in ("G", "GAMMA"):
        return r"$\Gamma$"
    l = l.replace("Sigma", r"\Sigma")
    m = re.fullmatch(r"(\\?[A-Za-z]+)_(\d)", l)
    return (f"${m.group(1)}_{m.group(2)}$" if m.group(1).startswith("\\") else f"$\\mathrm{{{m.group(1)}}}_{m.group(2)}$") if m else (f"${l}$" if l.startswith("\\") else l)


def load_bands(f, gap=0.025):
    t = Path(f).read_text().splitlines()
    lab, pos = t[0].split()[1:], [float(x) for x in t[1].split()[1:]]
    d = np.loadtxt(f); x, w = d[:, 0].copy(), d[:, 1:]
    span = x[-1] - x[0]
    # disconnected branches: two consecutive labels at the same position -> split + visual gap
    breaks = [i for i in range(len(pos) - 1) if abs(pos[i + 1] - pos[i]) < 1e-9]
    segs, ticks, start, shift = [], [], 0, 0.0
    for b in breaks:
        p = pos[b]
        i = int(np.where(np.isclose(x, p))[0][0])          # last row of the branch ending at p
        while i + 1 < len(x) and np.isclose(x[i + 1], p) and np.allclose(w[i + 1], w[i], atol=1e-6):
            i += 1
        segs.append((x[start:i + 1] + shift, w[start:i + 1])); start = i + 1
        shift += gap * span
    segs.append((x[start:] + shift, w[start:]))
    # tick positions with shifts; merge "A|B" labels at a break
    tl, tp, sh, bi = [], [], 0.0, set(breaks)
    k = 0
    while k < len(pos):
        if k in bi:
            tl.append(pretty(lab[k]) + "|" + pretty(lab[k + 1]))
            tp.append(pos[k] + sh + gap * span / 2); sh += gap * span; k += 2
        else:
            tl.append(pretty(lab[k])); tp.append(pos[k] + sh); k += 1
    return segs, tl, tp, (x[0], x[-1] + shift)


