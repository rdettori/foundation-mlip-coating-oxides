"""Mode-resolved population conductivity kappa_P from an ALAMODE 2.0.2 PREFIX.kappa.h5 (RTA, three-phonon).

kappa_P(ab) = 1/(N V) sum_{q j} c_qj <v_a v_b>_star tau_qj, tau = 1/(2 Gamma), with the Gamma acoustic modes
(omega < 1e-3 cm^-1) left out. Checked Dec 22: reproduces kappa/kappa_peierls of the h5 file to the printed digits
for all four oxides and all six methods on the meshes of Table 3 (velocity_diad is stored in the order of the
stars, equiv_offsets gives the slices)."""
import h5py
import numpy as np

KB = 1.380649e-23
HBAR = 1.054571817e-34
C_CM = 2.99792458e10          # cm/s
BOHR = 0.529177210903e-10     # m


def modes(path, T=300.0, eps=1e-3):
    """Return (frequencies [nk, nb] in cm^-1, kappa contributions [nk, nb, 3, 3] in W/mK, kappa_peierls of the file)."""
    with h5py.File(path, "r") as f:
        s = f["scattering/3ph"]
        fr = s["frequencies"][()]
        nk, nb = fr.shape
        Ts = f["metadata/temperatures"][()]
        it = int(np.argmin(abs(Ts - T)))
        if abs(Ts[it] - T) > 1e-6:
            raise ValueError(f"T = {T} K not in {path}")
        g = s["gamma"][()].reshape(nk, nb, len(Ts))[:, :, it]
        vd = s["velocity_diad"][()]
        eo = s["equiv_offsets"][()]
        V = f["metadata/PrimitiveCell/volume"][()] * BOHR ** 3
        kp = f["kappa/kappa_peierls"][it]
    N = vd.shape[0]
    K = np.zeros((nk, nb, 3, 3))
    for i in range(nk):
        vv = vd[eo[i]:eo[i + 1]].sum(0)
        for j in range(nb):
            if fr[i, j] < eps or g[i, j] <= 0:
                continue
            om = fr[i, j] * 2 * np.pi * C_CM
            x = HBAR * om / (KB * T)
            cv = KB * x * x * np.exp(x) / np.expm1(x) ** 2
            tau = 1.0 / (2 * g[i, j] * 2 * np.pi * C_CM)
            K[i, j] = cv * vv[j] * tau / (N * V)
    return fr, K, kp


def cumulative(path, T=300.0):
    """Sorted frequencies and cumulative kappa_P (trace/3, W/mK) at temperature T."""
    fr, K, _ = modes(path, T)
    tr = np.trace(K, axis1=2, axis2=3).ravel() / 3
    w = fr.ravel()
    o = np.argsort(w)
    return w[o], np.cumsum(tr[o])
