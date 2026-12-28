"""MatterSim 1:1 repeat of the DFT reference (user decisions, Nov 19): every property at MatterSim's own
equilibrium, with the DFT setups (supercells, displacement amplitudes, patterns and random vectors,
cutoffs, regression methods, q-meshes, temperatures; NAC with the DFT Born charges and eps_inf, which an
MLIP cannot provide), plus force/stress parity on the identical DFT configurations.
MatterSim v1.0.0-5M (+ D3(BJ), VASP IVDW = 12 parameters, for quartz): common/mlcalc.py.

Subcommands (python3 ms1to1.py CMD [args]):
  relax          equilibrium structures (symmetry fixed, BFGS on cell + ions, fmax 0.2 meV/A)
  anharm NAME    MatterSim copy of Anharmonic/NAME as Anharmonic/NAME_ms (same supercell matrix, atom order,
                 harmonic patterns, random vectors) and its forces; joint fit on the DFT joint-fit subset
"""
import os
import sys
import json
import time
import shutil
from pathlib import Path

import numpy as np
from ase.io import read, write
from ase.constraints import FixSymmetry
from ase.filters import FrechetCellFilter
from ase.optimize import BFGS, FIRE

ROOT = Path("/home/rdettori/Projects/ET_Coatings")
TAG = os.environ.get("MLIP", "ms")      # Dec 1: other uMLIPs through the same pipeline (common/mlcalc.py MODELS)
MS = ROOT / "MatterSim_1to1" if TAG == "ms" else ROOT / "MLIP_1to1" / TAG
SUF = f"_{TAG}"                          # Anharmonic/NAME<SUF>: NAME_ms (MatterSim), NAME_mace, ...
AN = ROOT / "Anharmonic"
sys.path.insert(0, str(ROOT / "MatterSim_1to1" / "common"))
from mlcalc import get_calc, MODELS
MODEL_NAME = MODELS[TAG][0]

RELAX = {"SiO2_quartz": ROOT / "PBE_D3/relax/SiO2_quartz", "GeO2_P42mnm": ROOT / "VASP/ISIF3_PBEsol/GeO2/P42mnm",
         "TiO2_I41amd": ROOT / "VASP/ISIF3_PBEsol/TiO2/I41amd", "Ta2O5_C2c": ROOT / "VASP/ISIF3_PBEsol/Ta2O5/C2c"}
# production DFT force-constant data sets: material, base set (owner of conventional.vasp), rand indices of the
# DFT joint fit (fit/joint_ols/DFSET: 17+150, 5+30, 6+30, 22+150 configurations)
DATASETS = {"SiO2_quartz_lf": ("SiO2_quartz", "SiO2_quartz", range(150)),
            "GeO2_P42mnm_lf": ("GeO2_P42mnm", "GeO2_P42mnm", range(30)),
            "TiO2_I41amd_lfk": ("TiO2_I41amd", "TiO2_I41amd", range(30)),
            "Ta2O5_C2c_lf": ("Ta2O5_C2c", "Ta2O5_C2c", range(150))}
FMAX = 2e-4          # eV/A (cell DOF: |V sigma|/N, i.e. ~0.03 kB for these cells)
_CALC = {}


def calc(material):
    if material not in _CALC:
        _CALC[material] = get_calc(material)
    return _CALC[material]


def log(msg):
    with open(MS / "progress.txt", "a") as fh:
        fh.write(f"[{time.strftime('%F %T')}] {os.uname().nodename}: {msg}\n")
    print(msg, flush=True)


def stress_kB(a):
    return a.get_stress() * 1602.1766208        # eV/A^3 -> kB (ASE sign: tensile positive)


def relax(atoms, material, mode="full", fmax=FMAX, steps=3000, logfile=None):
    """mode: full (cell + ions), volume (shape + ions at fixed volume), ions (fixed cell). Symmetry fixed
    (FixSymmetry, symprec 1e-3, as refine_symmetry in the DFT protocols). Returns relaxed copy + info."""
    a = atoms.copy()
    a.calc = calc(material)
    a.set_constraint(FixSymmetry(a, symprec=1e-3))
    obj = a if mode == "ions" else FrechetCellFilter(a, constant_volume=(mode == "volume"))
    for Opt in (BFGS, FIRE, BFGS):
        opt = Opt(obj, logfile=logfile)
        if opt.run(fmax=fmax, steps=steps):
            break
    f = a.get_forces(); s = stress_kB(a)
    info = dict(max_force_meV=float(1000 * np.abs(f).max()), stress_kB=s.tolist(), E0_eV=float(a.get_potential_energy()),
                V_A3=float(a.get_volume()), cellpar=a.cell.cellpar().tolist(), nat=len(a),
                pressure_kB=float(-s[:3].mean()), deviatoric_kB=float(s[:3].max() - s[:3].min() + 2 * np.abs(s[3:]).max()),
                converged=bool(np.abs(f).max() < fmax * 1.5))
    a.set_constraint(); a.calc = None
    return a, info


def cmd_relax():
    out = {}
    d = MS / "eq"; d.mkdir(exist_ok=True)
    for material, rdir in RELAX.items():
        res = {}
        for tag, src in (("relaxdir", rdir / "CONTCAR"), ("conventional", AN / material / "conventional.vasp")):
            a0 = read(src)
            a, info = relax(a0, material, "full", logfile=str(d / f"{material}_{tag}.log"))
            write(d / f"{material}_{tag}.vasp", a, format="vasp", direct=True, sort=False)
            info["dft_cellpar"] = a0.cell.cellpar().tolist(); info["dft_V_A3"] = float(a0.get_volume())
            res[tag] = info
            log(f"relax {material} [{tag}]: V {info['V_A3']:.3f} (DFT {a0.get_volume():.3f}) A^3, "
                f"cellpar {np.round(info['cellpar'], 4).tolist()}, max|F| {info['max_force_meV']:.3f} meV/A, "
                f"stress {np.round(info['stress_kB'], 3).tolist()} kB")
        out[material] = res
    (d / "relax.json").write_text(json.dumps(out, indent=1))


def same_order(a, b, tol=0.03):
    """same species sequence and fractional positions within tol (MatterSim vs DFT internal coordinates)"""
    assert a.get_chemical_symbols() == b.get_chemical_symbols(), "species order differs"
    d = (a.get_scaled_positions() - b.get_scaled_positions() + 0.5) % 1 - 0.5
    assert np.abs(d).max() < tol, f"fractional positions differ by {np.abs(d).max():.3f}"
    return float(np.abs(d).max())


def evaluate(atoms_list, material):
    """MatterSim (+D3) energy, forces, stress for a list of configurations"""
    c = calc(material); out = []
    for a in atoms_list:
        b = a.copy(); b.calc = c
        out.append((b.get_potential_energy(), b.get_forces().copy(), b.get_stress().copy()))
    return out


def cmd_anharm(name):
    """MatterSim copy of the DFT force-constant data set NAME -> Anharmonic/NAME_ms, forces, joint fit"""
    sys.path.insert(0, str(AN))
    import run_cubic as RC
    import fit_cubic as FC
    from alamode_lib import write_alm_in
    material, base, joint_idx = DATASETS[name]
    src, w = AN / name, AN / f"{name}{SUF}"
    (w / "forces").mkdir(parents=True, exist_ok=True)
    info = json.loads((src / "setup.json").read_text())
    conv = read(MS / "eq" / f"{material}_conventional.vasp")
    dconv, dsup = read(src / "conventional.vasp"), read(src / "supercell.vasp")
    s = conv.repeat(tuple(info["supercell"]))
    dmax = (same_order(conv, dconv), same_order(s, dsup))
    write(w / "conventional.vasp", conv, format="vasp", direct=True, sort=False)
    write(w / "supercell.vasp", s, format="vasp", direct=True, sort=False)
    shutil.copy(src / "random_disp.npy", w / "random_disp.npy")
    shutil.copy(src / f"{name}.pattern_HARMONIC", w / f"{name}{SUF}.pattern_HARMONIC")
    info.update(name=f"{name}{SUF}", copied_from=str(src), half_width=round(RC.half_width(s), 3),
                mlip=dict(tag=TAG, model=MODEL_NAME, d3=material.startswith("SiO2"),
                               conventional_from=str(MS / "eq" / f"{material}_conventional.vasp"),
                               max_frac_shift_vs_dft=dmax))
    info.pop("kmesh", None)
    (w / "setup.json").write_text(json.dumps(info, indent=1))
    # reference supercell and every configuration of the DFT set (patterns at 0.02 A, random vectors as stored)
    jobs = RC.job_list(f"{name}{SUF}", info, s)
    todo = [(t, a, d) for t, a, d in jobs if not (w / "forces" / f"{t}.npz").exists()]
    if not (w / "f_ref.npy").exists():
        e, f, st = evaluate([s], material)[0]
        np.save(w / "f_ref.npy", f); (w / "ref.json").write_text(json.dumps(dict(energy=float(e), stress=st.tolist())))
    for (t, a, d), (e, f, st) in zip(todo, evaluate([a for _, a, _ in todo], material)):
        np.savez(w / "forces" / f"{t}.npz", disp=d, force=f, energy=e, stress=st)
    f_ref = np.load(w / "f_ref.npy")
    log(f"anharm {name}{SUF}: {len(jobs)} configurations ({len(todo)} new), reference max|F| "
        f"{1000 * np.abs(f_ref).max():.3f} meV/A, max frac shift vs DFT {dmax[1]:.4f}")
    # fits as fit_cubic.py, with the random subset of the DFT joint fit
    fit = w / "fit"; kd, cut = info["kd"], info["cubic_cutoff"]; res = {}
    d = fit / "harm"; d.mkdir(parents=True, exist_ok=True)
    res["harm_configs"] = FC.dfset(w, "harm", d / "DFSET")
    write_alm_in(d / "alm_opt.in", f"{name}{SUF}", "optimize", s, kd, norder=1, dfset="DFSET")
    res["harm_fit_error_%"] = FC.fit_error(FC.alm(d, "alm_opt.in"))
    d = fit / "cubic_ols"; d.mkdir(parents=True, exist_ok=True)
    res["random_configs"] = FC.dfset(w, "rand", d / "DFSET", joint_idx)
    d = fit / "joint_ols"; d.mkdir(parents=True, exist_ok=True)
    (d / "DFSET").write_text((fit / "harm" / "DFSET").read_text() + (fit / "cubic_ols" / "DFSET").read_text())
    write_alm_in(d / "alm_opt.in", f"{name}{SUF}", "optimize", s, kd, norder=2, cubic_cutoff_ang=cut, dfset="DFSET")
    res["joint_ols_fit_error_%"] = FC.fit_error(FC.alm(d, "alm_opt.in", threads=int(os.environ.get("OMP_NUM_THREADS", 16))))
    (fit / "summary.json").write_text(json.dumps(res, indent=1))
    log(f"anharm {name}{SUF}: fits {res}")


def ase_to_vasp_kB(s):
    """ASE stress (Voigt xx yy zz yz xz xy, tensile positive, eV/A^3) -> VASP 'in kB' (XX YY ZZ XY YZ ZX,
    compressive positive), the format of Mechanics/*/result.json read by Mechanics/analyze_elastic.py"""
    return (-np.asarray(s) * 1602.1766208)[[0, 1, 2, 5, 3, 4]].tolist()


def cmd_elastic():
    """Mechanics/run_mech.py with MatterSim: B (stress-strain, +/-0.5 and +/-1 %, ions relaxed with the
    strained cell's symmetry fixed; clamped-ion stress of the affinely strained cell) and A (GeO2 E(V) at
    V/V0 = 0.92 ... 1.08, shape and ions relaxed at fixed volume)."""
    sys.path.insert(0, str(ROOT / "Mechanics"))
    import run_mech as RM
    base = MS / "Mechanics"
    for material in RM.ORDER:
        a0 = read(MS / "eq" / f"{material}_relaxdir.vasp")
        for j in [None] + list(range(6)):
            for dl in ((0.0,) if j is None else RM.DELTAS):
                d = base / "elastic" / material / ("ref" if j is None else f"e{j + 1}_{dl:+.3f}")
                if (d / "result.json").exists():
                    continue
                d.mkdir(parents=True, exist_ok=True)
                a = a0.copy()
                if j is not None:
                    a.set_cell(a.cell[:] @ (np.eye(3) + RM.voigt_strain(j, dl)).T, scale_atoms=True)
                clamped = evaluate([a], material)[0][2]
                r, info = relax(a, material, "ions", fmax=1e-4)
                write(d / "CONTCAR", r, format="vasp", direct=True, sort=False)
                res = dict(kind="strain", name=material, j=j, delta=dl, stress_kB_vasp=ase_to_vasp_kB(np.array(info["stress_kB"]) / 1602.1766208), clamped_stress_kB_vasp=ase_to_vasp_kB(clamped),
                           max_force_meV=info["max_force_meV"], E0_eV=info["E0_eV"], volume_A3=info["V_A3"])
                (d / "result.json").write_text(json.dumps(res, indent=1))
        log(f"elastic {material}: done")
    a0 = read(MS / "eq" / "GeO2_P42mnm_relaxdir.vasp"); v0 = a0.get_volume()
    for s in RM.EOS_S:
        d = base / "eos" / "GeO2_P42mnm" / f"v{s:.3f}"
        if (d / "relax.json").exists():
            continue
        d.mkdir(parents=True, exist_ok=True)
        a = a0.copy(); a.set_cell(a.cell[:] * s ** (1 / 3), scale_atoms=True)
        r, info = relax(a, "GeO2_P42mnm", "volume", fmax=1e-4)
        info["s"] = s
        write(d / "CONTCAR", r, format="vasp", direct=True, sort=False)
        (d / "relax.json").write_text(json.dumps(info, indent=1))
    log("elastic: GeO2 E(V) done")


def swap_cell(txt, conv_dft, conv_ms):
    """replace the &cell block of an anphon input (DFT primitive cell) by the MatterSim one obtained with the
    same lattice transformation from the conventional cell; checks that the transformation is half-integer"""
    import re
    m = re.search(r"(&cell\s*\n\s*)(\S+)(\s*\n)(.*?)(\n/)", txt, re.S)
    scale = float(m.group(2))
    P = np.array([[float(x) for x in l.split()] for l in m.group(4).strip().splitlines()])
    M = P @ np.linalg.inv(conv_dft)
    Mr = np.round(2 * M) / 2
    assert np.abs(M - Mr).max() < 2e-3, f"non half-integer cell transformation:\n{M}"
    Pms = Mr @ conv_ms
    blk = "\n".join("    " + " ".join(f"{x:.13f}" for x in row) for row in Pms)
    return txt[:m.start(4)] + blk + txt[m.end(4):], Pms


def cmd_kappa(name, run=True):
    """kappa/<qdir>/ templates for NAME_ms from the DFT ones (same q-mesh, NAC, BORNINFO, masses, temperatures)
    and the joint-fit kappa on each mesh, as kappa.py"""
    import re, subprocess
    material = DATASETS[name][0]
    src, w = AN / name, AN / f"{name}{SUF}"
    cd, cm = read(src / "conventional.vasp").cell[:], read(w / "conventional.vasp").cell[:]
    fc2 = MS / "phonons" / "sc443" / "SiO2_quartz.xml" if material == "SiO2_quartz" else None
    for qsrc in sorted(src.glob("kappa/q*x*x*")):
        if not (qsrc / "rta.in").exists():
            continue
        q = w / "kappa" / qsrc.name; q.mkdir(parents=True, exist_ok=True)
        t = (qsrc / "rta.in").read_text()
        t = re.sub(r"PREFIX\s*=\s*\S+", f"PREFIX = {name}{SUF}", t)
        t = re.sub(r"FCSXML\s*=\s*\S+", lambda _: f"FCSXML = {w / 'fit/joint_ols' / (name + SUF + '.xml')}", t)
        if "FC2XML" in t:
            assert fc2 is not None and fc2.exists(), f"{name}: MatterSim FC2XML {fc2} missing"
            t = re.sub(r"FC2XML\s*=\s*\S+", lambda _: f"FC2XML = {fc2}", t)
        t, _ = swap_cell(t, cd, cm)
        (q / "rta.in").write_text(t)
        shutil.copy(qsrc / "BORNINFO", q / "BORNINFO")
        if run and not (q / f"{name}{SUF}.kl").exists():
            nproc = os.environ.get("NPROC", "48")
            subprocess.run(["/home/rdettori/anaconda3/envs/alamode/bin/mpirun", "-n", nproc,
                            "/home/rdettori/Softwares/alamode/_build/anphon/anphon", "rta.in"], cwd=q,
                           stdout=open(q / "rta.log", "w"), stderr=subprocess.STDOUT, check=True,
                           env=dict(os.environ, OMP_NUM_THREADS="1"))
            subprocess.run(["python3", str(AN / "kappa_fix.py"), str(q / f"{name}{SUF}.result"), str(q / f"{name}{SUF}.kl")],
                           capture_output=True, check=True)
            k = np.loadtxt(q / f"{name}{SUF}.kl_fixed"); r = k[np.argmin(np.abs(k[:, 0] - 300))]
            log(f"kappa {name}{SUF} {qsrc.name}: kappa(300 K) diag {np.round(np.diag(r[1:10].reshape(3, 3)), 2).tolist()}")


def harmonic_set(name, conv_atoms, sc, wd, material, signs=(1.0,), dft_wd=None):
    """FC2 of conv.repeat(sc) as run_kconv.run_one / run_qha.phonons_pm: ALM patterns at 0.02 A (one-sided,
    or +/- with duplicates removed), reference forces subtracted, ALM optimize (NORDER 1, no cutoff)."""
    sys.path.insert(0, str(ROOT / "Phonon_PBEsol_kconv")); sys.path.insert(0, str(ROOT / "Alamode_convergence"))
    import run_kconv as K
    wd.mkdir(parents=True, exist_ok=True)
    if (wd / f"{name}.xml").exists():
        return
    kd = K.species_order(conv_atoms)
    s = conv_atoms.repeat(sc)
    K.write_alm_in(wd / "alm_suggest.in", name, "suggest", s, kd, norder=1)
    K.run_alm(wd / "alm_suggest.in", wd / "alm_suggest.log")
    if dft_wd is not None:       # identical displacement patterns as the DFT set
        assert (wd / f"{name}.pattern_HARMONIC").read_text() == (dft_wd / f"{name}.pattern_HARMONIC").read_text(), \
            f"{wd}: ALM patterns differ from the DFT set"
    patterns = K.parse_patterns_norder(wd, name, norder=1)
    jobs, seen = [], set()
    for p in patterns:
        for sign in signs:
            a, d = K.build_displaced_atoms(s, p, sign * K.DISP_MAGNITUDE)
            key = (np.round(d, 6) + 0.0).tobytes()
            if key not in seen:
                seen.add(key); jobs.append((a, d))
    res = evaluate([s] + [a for a, _ in jobs], material)
    f_ref = res[0][1]
    K.write_dfset(wd / "DFSET", [d for _, d in jobs], [r[1] - f_ref for r in res[1:]])
    np.save(wd / "f_ref.npy", f_ref)
    K.write_alm_in(wd / "alm_optimize.in", name, "optimize", s, kd, norder=1, cutoff_ang=None, dfset="DFSET")
    if not K.run_alm(wd / "alm_optimize.in", wd / "alm_optimize.log"):
        raise RuntimeError(f"{wd}: alm optimize failed")
    log(f"harmonic {wd.relative_to(MS)}: {len(patterns)} patterns -> {len(jobs)} configurations, "
        f"reference max|F| {1000 * np.abs(f_ref).max():.3f} meV/A")


def nac_copy(dft_nac, ms_nac, conv_dft, conv_ms, fcsxml=None):
    """DFT NAC anphon input (bands) + BORNINFO with the MatterSim cell; same atom order, so BORNINFO is valid"""
    import re, subprocess
    ms_nac.mkdir(parents=True, exist_ok=True)
    t = (dft_nac / "anphon_bands.in").read_text()
    if fcsxml is not None:
        t = re.sub(r"FCSXML\s*=\s*\S+", lambda _: f"FCSXML = {fcsxml}", t)
    t, _ = swap_cell(t, conv_dft, conv_ms)
    (ms_nac / "anphon_bands.in").write_text(t)
    shutil.copy(dft_nac / "BORNINFO", ms_nac / "BORNINFO")
    subprocess.run(["/home/rdettori/Softwares/alamode/_build/anphon/anphon", "anphon_bands.in"], cwd=ms_nac, check=True,
                   stdout=open(ms_nac / "anphon_bands.log", "w"), stderr=subprocess.STDOUT,
                   env={"OMP_NUM_THREADS": "8", "PATH": "/usr/bin:/bin"})


def cmd_qha(name, s):
    """run_qha.task_tight with MatterSim: fixed-volume relaxation at s V0(MatterSim), harmonic set as the DFT
    phonon_lf set (same supercell, patterns, one-sided or +/-), NAC with the DFT BORNINFO of the same s,
    thermodynamics on the fixed q-mesh (run_qha.thermo)"""
    sys.path.insert(0, str(ROOT / "QHA"))
    import run_qha as Q
    _, functional, sc, centered, vols = Q.STRUCTURES[name]
    material = name.replace("_tight", "")
    w, dw = MS / "QHA" / name / f"v{s:.3f}", ROOT / "QHA" / name / f"v{s:.3f}"
    if (w / "DONE_lf").exists():
        return
    (w / "relax").mkdir(parents=True, exist_ok=True)
    if not (w / "relax" / "relax.json").exists():
        a0 = read(MS / "eq" / f"{material}_relaxdir.vasp")
        a = a0.copy(); a.set_cell(a.cell[:] * s ** (1 / 3), scale_atoms=True)
        r, info = relax(a, material, "volume", fmax=1e-4)
        info["s"] = s
        write(w / "relax" / "CONTCAR", r, format="vasp", direct=True, sort=False)
        (w / "relax" / "relax.json").write_text(json.dumps(info, indent=1))
    _, _, conv = Q.K.conventional_cell_and_path(read(w / "relax" / "CONTCAR"), Q.SYMPREC)
    _, _, dconv = Q.K.conventional_cell_and_path(read(dw / "relax" / "CONTCAR"), Q.SYMPREC)
    same_order(conv, dconv)
    wd = w / "phonon_lf" / name / "gamma_k111"; dwd = dw / "phonon_lf" / name / "gamma_k111"
    harmonic_set(name, conv, sc, wd, material, signs=(1.0,) if name in Q.ONE_SIDED else (1.0, -1.0), dft_wd=dwd)
    nac = "prim_NAC" if centered else "nac"
    nac_copy(dwd / nac, wd / nac, dconv.cell[:], conv.cell[:])
    mesh = Q.thermo(name, wd / nac)
    (w / "DONE_lf").touch()
    log(f"qha {name} s={s:.3f}: done (thermo mesh {mesh})")


def cmd_sc443():
    """quartz 4x4x3 harmonic set (transport FC2 of quartz; DFT: PBE_D3/phonon_lf/sc443, run_kconv.run_one Gamma
    rung = one-sided ALM patterns) + NAC bands with the DFT BORNINFO"""
    sys.path.insert(0, str(ROOT / "Phonon_PBEsol_kconv")); sys.path.insert(0, str(ROOT / "Alamode_convergence"))
    import run_kconv as K
    dwd = ROOT / "PBE_D3/phonon_lf/sc443/SiO2_quartz/gamma_k111"
    wd = MS / "phonons" / "sc443"
    _, _, conv = K.conventional_cell_and_path(read(MS / "eq" / "SiO2_quartz_relaxdir.vasp"), 1e-3)
    _, _, dconv = K.conventional_cell_and_path(read(ROOT / "PBE_D3/relax/SiO2_quartz/CONTCAR"), 1e-3)
    same_order(conv, dconv)
    harmonic_set("SiO2_quartz", conv, (4, 4, 3), wd, "SiO2_quartz", dft_wd=dwd)
    nac_copy(dwd / "nac", wd / "nac", dconv.cell[:], conv.cell[:], fcsxml=wd / "SiO2_quartz.xml")
    log("sc443 quartz: done")


def cmd_parity():
    """MatterSim on the identical DFT configurations of the four production force-constant sets: forces
    relative to each method's own undisplaced-supercell forces (both at the DFT geometry), errors as
    rms(dF)/rms(F_DFT) per subset; for +/-u pairs also the odd (FC2-like) and even (FC3-like) parts.
    Plus the MatterSim pressure and residual force at the DFT equilibrium geometries."""
    out = {}
    for name, (material, _, _) in DATASETS.items():
        w = AN / name
        s = read(w / "supercell.vasp")
        fd_ref = np.load(w / "f_ref.npy")
        files = sorted((w / "forces").glob("*.npz"))
        data = [np.load(f) for f in files]
        confs = []
        for d in data:
            a = s.copy(); a.positions = s.positions + d["disp"]; confs.append(a)
        res = evaluate([s] + confs, material)
        fm_ref = res[0][1]
        tags = [f.stem for f in files]
        dF_dft = {t: d["force"] - fd_ref for t, d in zip(tags, data)}
        dF_ms = {t: r[1] - fm_ref for t, r in zip(tags, res[1:])}
        info = json.loads((w / "setup.json").read_text())
        ext = info.get("extensions") or []
        pair_start = min([e[0] for e in ext if len(e) > 4 and e[4]] or [10 ** 6])
        groups = {"harmonic 0.02 A": [t for t in tags if t.startswith("harm")],
                  "random 0.04 A": [t for t in tags if t.startswith("rand") and int(t[5:]) < pair_start],
                  "pairs 0.06 A": [t for t in tags if t.startswith("rand") and int(t[5:]) >= pair_start]}
        r = dict(ref_force_ms_at_dft_geometry_max_meV=float(1000 * np.abs(fm_ref).max()),
                 ref_stress_ms_at_dft_geometry_kB=(res[0][2] * 1602.1766208).tolist())
        for g, ts in groups.items():
            if not ts:
                continue
            A = np.concatenate([dF_dft[t].ravel() for t in ts]); B = np.concatenate([dF_ms[t].ravel() for t in ts])
            r[g] = dict(n=len(ts), rms_dft_meV=float(1000 * np.sqrt(np.mean(A ** 2))),
                        rms_err_meV=float(1000 * np.sqrt(np.mean((B - A) ** 2))),
                        rel_err=float(np.sqrt(np.mean((B - A) ** 2) / np.mean(A ** 2))),
                        scale_fit=float(np.dot(A, B) / np.dot(A, A)))
            if g.startswith("pairs"):
                ev, od = [], []
                for t in ts[::2]:
                    u = f"rand_{int(t[5:]) + 1:03d}"
                    ev.append(((dF_dft[t] + dF_dft[u]) / 2).ravel()); ev.append(((dF_ms[t] + dF_ms[u]) / 2).ravel())
                    od.append(((dF_dft[t] - dF_dft[u]) / 2).ravel()); od.append(((dF_ms[t] - dF_ms[u]) / 2).ravel())
                for lab, arr in (("even (cubic)", ev), ("odd (harmonic+quartic)", od)):
                    A = np.concatenate(arr[0::2]); B = np.concatenate(arr[1::2])
                    r[g][lab] = dict(rms_dft_meV=float(1000 * np.sqrt(np.mean(A ** 2))),
                                     rel_err=float(np.sqrt(np.mean((B - A) ** 2) / np.mean(A ** 2))),
                                     scale_fit=float(np.dot(A, B) / np.dot(A, A)))
        out[name] = r
        log(f"parity {name}: " + "; ".join(f"{g} rel.err {v['rel_err']:.3f} (scale {v['scale_fit']:.3f})"
                                          for g, v in r.items() if isinstance(v, dict) and "rel_err" in v))
    d = MS / "analysis"; d.mkdir(exist_ok=True)
    (d / "parity_forces.json").write_text(json.dumps(out, indent=1))


PBE_BASES = {"GeO2_P42mnm_lf": "GeO2_P42mnm", "TiO2_I41amd_lfk": "TiO2_I41amd", "Ta2O5_C2c_lf": "Ta2O5_C2c"}


def _rel(A, B):
    return dict(rms_ref_meV=float(1000 * np.sqrt(np.mean(A ** 2))), rms_err_meV=float(1000 * np.sqrt(np.mean((B - A) ** 2))),
                rel_err=float(np.sqrt(np.mean((B - A) ** 2) / np.mean(A ** 2))), scale_fit=float(np.dot(A, B) / np.dot(A, A)))


def cmd_parity_pbe():
    """Dec 1: the uMLIP against the PBE reference on identical configurations (PBE_ref/README.md):
    BASE_pbex = the PBEsol configurations (PBEsol geometry), BASE_pbe = the same displacements at the PBE
    equilibrium. Forces relative to each method's own undisplaced supercell. For _pbex also PBE vs PBEsol
    (the functional offset in the forces) and the uMLIP vs PBEsol on the same subset."""
    out = {}
    for base, material in PBE_BASES.items():
        for variant in ("pbex", "pbe"):
            w = AN / f"{base}_{variant}"
            files = sorted(f for f in (w / "forces").glob("*.npz") if not f.name.startswith("tmp_")) if w.exists() else []
            if not (w / "f_ref.npy").exists() or not files:
                continue
            s = read(w / "supercell.vasp"); fp_ref = np.load(w / "f_ref.npy")
            data = [np.load(f) for f in files]; tags = [f.stem for f in files]
            confs = []
            for d in data:
                a = s.copy(); a.positions = s.positions + d["disp"]; confs.append(a)
            res = evaluate([s] + confs, material)
            fm_ref = res[0][1]
            dF_p = {t: d["force"] - fp_ref for t, d in zip(tags, data)}
            dF_m = {t: r[1] - fm_ref for t, r in zip(tags, res[1:])}
            r = dict(geometry=json.loads((w / "setup.json").read_text())["geometry"], n=len(tags),
                     ref_force_mlip_max_meV=float(1000 * np.abs(fm_ref).max()),
                     ref_pressure_mlip_kB=float(-np.mean(res[0][2][:3]) * 1602.1766208))
            for g, ts in (("harmonic 0.02 A", [t for t in tags if t.startswith("harm")]),
                          ("random 0.04 A", [t for t in tags if t.startswith("rand")])):
                if not ts:
                    continue
                A = np.concatenate([dF_p[t].ravel() for t in ts]); B = np.concatenate([dF_m[t].ravel() for t in ts])
                r[g] = dict(n=len(ts), mlip_vs_pbe=_rel(A, B))
                if variant == "pbex":
                    bw = AN / base; fs_ref = np.load(bw / "f_ref.npy")
                    C = np.concatenate([(np.load(bw / "forces" / f"{t}.npz")["force"] - fs_ref).ravel() for t in ts])
                    r[g]["pbe_vs_pbesol"] = _rel(C, A)          # reference PBEsol, PBE as the "model"
                    r[g]["mlip_vs_pbesol"] = _rel(C, B)
            out[f"{base}_{variant}"] = r
            log(f"parity_pbe {base}_{variant}: " + "; ".join(
                f"{g}: MLIP-PBE {v['mlip_vs_pbe']['rel_err']:.3f} (scale {v['mlip_vs_pbe']['scale_fit']:.3f})"
                + (f", PBE-PBEsol {v['pbe_vs_pbesol']['rel_err']:.3f} (scale {v['pbe_vs_pbesol']['scale_fit']:.3f})" if "pbe_vs_pbesol" in v else "")
                for g, v in r.items() if isinstance(v, dict)))
    d = MS / "analysis"; d.mkdir(exist_ok=True)
    (d / "parity_pbe.json").write_text(json.dumps(out, indent=1))


def cmd_disp():
    """Paper/scripts/prep_phonons.py with MatterSim force constants: the paper's bands.in / dos.in / BORNINFO
    of each case with the MatterSim FCSXML and cell -> MatterSim_1to1/phon/<case>"""
    import re, subprocess
    sys.path.insert(0, str(ROOT / "Phonon_PBEsol_kconv"))
    import run_kconv as K
    P = ROOT / "Paper/data/phon"
    conv = lambda f: K.conventional_cell_and_path(read(f), 1e-3)[2].cell[:]
    q = lambda n: (ROOT / "QHA" / n / "v1.000/relax/CONTCAR", MS / "QHA" / n / "v1.000/relax/CONTCAR",
                   MS / "QHA" / n / f"v1.000/phonon_lf/{n}/gamma_k111/{n}.xml")
    cases = {"quartz": (ROOT / "PBE_D3/relax/SiO2_quartz/CONTCAR", MS / "eq/SiO2_quartz_relaxdir.vasp",
                        MS / "phonons/sc443/SiO2_quartz.xml"),
             "GeO2": q("GeO2_P42mnm_tight"), "anatase_g442": q("TiO2_I41amd_tight"), "Ta2O5": q("Ta2O5_C2c_tight"),
             "anatase": (None, None, AN / f"TiO2_I41amd_lfk{SUF}/fit/joint_ols/TiO2_I41amd_lfk{SUF}.xml")}
    for case, (fd, fm, xml) in cases.items():
        d = MS / "phon" / case; d.mkdir(parents=True, exist_ok=True)
        if case == "anatase":
            cd, cm = read(AN / "TiO2_I41amd_lfk/conventional.vasp").cell[:], read(AN / f"TiO2_I41amd_lfk{SUF}/conventional.vasp").cell[:]
        else:
            cd, cm = conv(fd), conv(fm)
        shutil.copy(P / case / "BORNINFO", d / "BORNINFO")
        for inp in ("bands.in", "dos.in"):
            t = re.sub(r"FCSXML\s*=\s*\S+", lambda _: f"FCSXML = {xml}", (P / case / inp).read_text())
            t, _ = swap_cell(t, cd, cm)
            (d / inp).write_text(t)
            subprocess.run(["/home/rdettori/Softwares/alamode/_build/anphon/anphon", inp], cwd=d, check=True,
                           stdout=open(d / (inp[:-3] + ".log"), "w"), stderr=subprocess.STDOUT,
                           env={"OMP_NUM_THREADS": "8", "PATH": "/usr/bin:/bin"})
        w = np.loadtxt(d / f"{case}.bands")[:, 1:]
        log(f"disp {case}: bands min {w.min():.2f} max {w.max():.1f} cm^-1 (DFT: "
            f"{np.loadtxt(P / case / f'{case}.bands')[:, 1:].min():.2f} / {np.loadtxt(P / case / f'{case}.bands')[:, 1:].max():.1f})")


QHA_SRC = {"SiO2_quartz_tight": "qha_result.json", "GeO2_P42mnm_tight": "qha_result.json",
           "TiO2_I41amd_tight": "qha_result.json", "Ta2O5_C2c_tight": "qha_result.json"}   # Dec 11: plain cubic + Gamma fix for all
APF = {"SiO2": 3, "GeO2": 3, "TiO2": 3, "Ta2O5": 7}


def qha_summary(root):
    """Table II quantities at 300 K from a QHA tree (DFT: QHA/, MatterSim: MatterSim_1to1/QHA/), computed as in
    Paper/scripts/fig_qha.py, plus the static B0 of a cubic fit of E0(V)"""
    import re
    out = {}
    for name, fn in QHA_SRC.items():
        r = json.loads((root / name / fn).read_text())
        T = np.array(r["T"]); i = int(np.argmin(np.abs(T - 300)))
        th = root / name / "v1.000/phonon_lf" / name / "gamma_k111/thermo"
        blk = re.search(r"Atomic positions in the primitive cell \(fractional\):\s*\n(.*?)\n\s*\n",
                        (th / "anphon.log").read_text(), re.S).group(1)
        nfu = len(blk.strip().splitlines()) / APF[name.split("_")[0]]
        d = np.loadtxt(th / f"{name}.thermo"); cv = np.interp(300, d[:, 0], d[:, 1] / nfu)
        aV, B, V = r["alpha_V"][i], r["B_GPa"][i], r["V_per_fu"][i]
        V0s, E0s = np.array(r["volumes_per_fu"]), np.array(r["static_E0_per_fu"])
        c = np.polyfit(V0s, E0s, 3); rt = np.roots(np.polyder(c)); rt = rt[np.isreal(rt)].real
        rt = rt[np.polyval(np.polyder(c, 2), rt) > 0]
        v0 = rt[np.argmin(np.abs(rt - V0s.mean()))]
        out[name] = dict(alpha_V=aV * 1e6, B_T=B, V_per_fu=V, gamma_th=aV * (B / 160.21766208) * V / (cv * 8.617333262e-5),
                         alpha_a=r["lattice"]["alpha_a"][i] * 1e6, alpha_b=r["lattice"]["alpha_b"][i] * 1e6,
                         alpha_c=r["lattice"]["alpha_c"][i] * 1e6, inside=bool(r["inside_sampled_range"][i]),
                         B0_static=float(v0 * np.polyval(np.polyder(c, 2), v0) * 160.21766208), V0_static=float(v0))
    return out


def cmd_qha_analysis():
    import runpy
    sys.path.insert(0, str(ROOT / "QHA"))
    import analyze_qha as A
    A.HERE = MS / "QHA"
    for name in QHA_SRC:
        A.analyze(name)
    argv = sys.argv; sys.argv = ["qha_split_fit.py", "Ta2O5_C2c_tight", "1.0"]
    runpy.run_path(str(ROOT / "QHA/qha_split_fit.py"), run_name="__main__"); sys.argv = argv
    lab = "MatterSim" if TAG == "ms" else TAG
    res = {"DFT": qha_summary(ROOT / "QHA"), lab: qha_summary(MS / "QHA")}
    (MS / "analysis").mkdir(exist_ok=True)
    (MS / "analysis/qha_summary.json").write_text(json.dumps(res, indent=1))
    for name in QHA_SRC:
        a, b = res["DFT"][name], res[lab][name]
        log(f"qha {name} (MS/DFT) 300 K: alpha_V {b['alpha_V']:.1f}/{a['alpha_V']:.1f}, B_T {b['B_T']:.0f}/{a['B_T']:.0f}, "
            f"gamma_th {b['gamma_th']:.2f}/{a['gamma_th']:.2f}, alpha_a,b,c {b['alpha_a']:.1f},{b['alpha_b']:.1f},{b['alpha_c']:.1f}/"
            f"{a['alpha_a']:.1f},{a['alpha_b']:.1f},{a['alpha_c']:.1f}, static B0 {b['B0_static']:.1f}/{a['B0_static']:.1f}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "qha_analysis":
        cmd_qha_analysis()
    if cmd == "disp":
        cmd_disp()
    if cmd == "parity":
        cmd_parity()
    if cmd == "parity_pbe":
        cmd_parity_pbe()
    if cmd == "qha":
        sys.path.insert(0, str(ROOT / "QHA"))
        import run_qha as Q
        names = sys.argv[2:] or list(Q.TIGHT)
        for n in names:
            for s in Q.STRUCTURES[n][4]:
                cmd_qha(n, s)
    if cmd == "sc443":
        cmd_sc443()
    if cmd == "kappa":                  # KAPPA_RUN=0: write the kappa/<q> templates (for scan.py) without the joint-fit runs
        for n in sys.argv[2:]:
            cmd_kappa(n, run=os.environ.get("KAPPA_RUN", "1") == "1")
    if cmd == "relax":
        cmd_relax()
    elif cmd == "anharm":
        for n in sys.argv[2:]:
            cmd_anharm(n)
    elif cmd == "elastic":
        cmd_elastic()
