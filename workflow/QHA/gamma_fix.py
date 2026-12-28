"""Remove the Gamma acoustic modes from the anphon QHA free energy (user decision, 11 Dec 2026).

anphon's thermodynamics keeps every mode with omega > 1e-8 Ry (0.001 cm^-1). With NONANALYTIC = 3 the three
acoustic modes at Gamma come out at about -0.1 to +0.1 cm^-1 (acoustic-sum-rule noise). The positive ones each add
(1/N_k) [w/2 + kT ln(1 - exp(-w/kT))], roughly (kT/N_k) ln(w/kT). Their number changes from volume to volume, which
puts T-linear jumps into F_vib(V). Diagnosis: QHA/diag_gamma/README.md.

The Gamma frequencies come from a Gamma-only anphon run with the same input as the thermo run (mesh 1 1 1,
PRINTEVEC = 1), stored in <thermo>/gamma/. The correction is exact: it removes precisely the Gamma acoustic terms
that anphon summed into the .thermo free energy.
"""
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np

ANPHON = "/home/rdettori/Softwares/alamode/_build/anphon/anphon"
RY2CM = 109737.315685
KB_CM = 0.69503476          # cm^-1 / K
CM2EV = 1.23984198e-4
EPS8_CM = 1e-8 * RY2CM      # anphon keeps modes with omega > eps8 (Ry)


def gamma_frequencies(thermo_dir):
    """All Gamma frequencies (cm^-1) and the thermo mesh size N_k; runs anphon once if needed."""
    th = Path(thermo_dir)
    t = (th / "anphon.in").read_text()
    nk = int(np.prod([int(x) for x in re.search(r"&kpoint\s*\n\s*2\s*\n\s*(\d+)\s+(\d+)\s+(\d+)", t).groups()]))
    g = th / "gamma"
    evec = next(g.glob("*.mesh.evec"), None) if g.exists() else None
    if evec is None:
        g.mkdir(exist_ok=True)
        fx = re.search(r"FCSXML\s*=\s*(\S+)", t).group(1)
        t = t.replace(fx, str((th / fx).resolve()))
        t = re.sub(r"&kpoint\n.*?\n/", "&kpoint\n  2\n  1 1 1\n/", t, flags=re.S)
        t += "&analysis\n  PRINTEVEC = 1\n/\n"
        (g / "anphon.in").write_text(t)
        shutil.copy(th / "BORNINFO", g / "BORNINFO")
        with open(g / "anphon.log", "w") as fh:
            subprocess.run([ANPHON, "anphon.in"], cwd=g, stdout=fh, stderr=subprocess.STDOUT, check=True,
                           env={"OMP_NUM_THREADS": "1", "PATH": "/usr/bin:/bin"})
        evec = next(g.glob("*.mesh.evec"))
    ev = np.array([float(l.split(":")[1]) for l in evec.read_text().splitlines() if l.startswith("### mode")])
    return np.sign(ev) * np.sqrt(np.abs(ev)) * RY2CM, nk


def correction_eV(thermo_dir, T, nfu_prim):
    """Gamma acoustic contribution that anphon included in F (eV per formula unit, one value per T).
    Subtract it from the .thermo free energy."""
    w, nk = gamma_frequencies(thermo_dir)
    ac = w[np.argsort(np.abs(w))[:3]]
    gap = np.sort(np.abs(w))[3]
    if np.abs(ac).max() > 1.0 or gap < 10.0:
        raise RuntimeError(f"{thermo_dir}: Gamma acoustic modes not isolated ({np.round(ac, 3)}, next {gap:.1f} cm^-1)")
    T = np.asarray(T, float)
    out = np.zeros_like(T)
    for x in ac[ac > EPS8_CM]:
        f = np.full_like(T, 0.5 * x)
        m = T > 0
        f[m] += KB_CM * T[m] * np.log1p(-np.exp(-x / (KB_CM * T[m])))
        out += f
    return out * CM2EV / nk / nfu_prim
