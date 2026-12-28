"""CPU speed benchmark of the uMLIPs of the 1:1 comparison (user request, Dec 1), through their ASE calculators
(the way they are used in the comparison; LAMMPS runs only MatterSim on these CPUs, see ~/Models/README.md).
Metric: wall time of one energy + forces + stress evaluation (a single model call), median over N calls on
configurations rattled by 0.01 A (fresh Atoms each time, so nothing is cached), after 2 warm-up calls; peak
resident memory. D3 is not included (it is the same for all models).
Structures (SET=crystal, default): the crystal supercells of the force-constant sets (anatase 216, quartz 243, Ta2O5
252 atoms) and ~900-1050-atom repeats of the conventional cells of the four oxides.
usage (pinning and threads set by run_bench.sh): python3 bench_mlip.py SPEC THREADS
  SPEC: ms | mace64 | mace32 | 7net | orb       (mace64 is the setting used in the comparison)
Writes bench_<SPEC>_t<THREADS>.json (SET=amorphous: ..._amorphous.json) next to this script.
"""
import os
import sys
import json
import time
import resource
import platform
from pathlib import Path

import numpy as np
from ase.io import read

ROOT = Path("/home/rdettori/Projects/ET_Coatings")
HERE = Path(__file__).parent
sys.path.insert(0, str(ROOT / "MatterSim_1to1/common"))
A = ROOT / "Anharmonic"
# (file, calls, repeat of that cell). Dec 1 (user): the paper contains no amorphous material, so the large systems
# are ~900-1050-atom crystal supercells; the amorphous set (SET=amorphous) is kept only for internal comparison
# with the production MD speeds of Amorphous/.
SETS = {"crystal": {"anatase_216": (A / "TiO2_I41amd_lfk/supercell.vasp", 5, (1, 1, 1)),
                    "quartz_243": (A / "SiO2_quartz_lf/supercell.vasp", 5, (1, 1, 1)),
                    "Ta2O5_252": (A / "Ta2O5_C2c_lf/supercell.vasp", 5, (1, 1, 1)),
                    "GeO2_1050": (A / "GeO2_P42mnm_lf/conventional.vasp", 3, (5, 5, 7)),
                    "anatase_864": (A / "TiO2_I41amd_lfk/conventional.vasp", 3, (6, 6, 2)),
                    "quartz_900": (A / "SiO2_quartz_lf/conventional.vasp", 3, (5, 5, 4)),
                    "Ta2O5_896": (A / "Ta2O5_C2c_lf/conventional.vasp", 3, (2, 4, 4))},
        "amorphous": {"aSiO2_1002": (ROOT / "Amorphous/SQ/SiO2/excl_s1/fixed.vasp", 3, (1, 1, 1)),
                      "aTiO2_999": (ROOT / "Amorphous/SQ/TiO2/excl_s1/fixed.vasp", 3, (1, 1, 1)),
                      "aTa2O5_1001": (ROOT / "Amorphous/SQ/Ta2O5/excl_s1/fixed.vasp", 3, (1, 1, 1))}}
SET = os.environ.get("SET", "crystal")
STRUCTS = SETS[SET]


def make(spec):
    import mlcalc
    if spec == "mace32":
        from mace.calculators import mace_mp
        return "MACE-MPA-0 (medium), float32", mace_mp(model="medium-mpa-0", device="cpu", default_dtype="float32",
                                                       dispersion=False)
    tag = {"mace64": "mace"}.get(spec, spec)
    name, ctor = mlcalc.MODELS[tag]
    return name + (", float64" if spec == "mace64" else ""), ctor()


def main():
    spec, nt = sys.argv[1], int(sys.argv[2])
    import torch
    torch.set_num_threads(nt)
    t0 = time.perf_counter()
    name, calc = make(spec)
    t_load = time.perf_counter() - t0
    out = dict(spec=spec, model=name, threads=nt, torch=torch.__version__, host=platform.node(),
               cpu_affinity=sorted(os.sched_getaffinity(0)), load_s=round(t_load, 2), results={})
    for key, (f, n, rep) in STRUCTS.items():
        a0 = read(f).repeat(rep)
        ts = []
        for i in range(n + 2):
            a = a0.copy(); a.rattle(0.01, seed=100 + i); a.calc = calc
            t = time.perf_counter()
            e = a.get_potential_energy(); a.get_forces(); a.get_stress()
            ts.append(time.perf_counter() - t)
        ts = np.array(ts[2:])
        out["results"][key] = dict(nat=len(a0), n=n, median_s=float(np.median(ts)), min_s=float(ts.min()),
                                   max_s=float(ts.max()), us_per_atom=float(1e6 * np.median(ts) / len(a0)),
                                   E_eV_atom=float(e / len(a0)))
        print(f"{spec} t{nt} {key}: {np.median(ts):.3f} s/call ({1e6 * np.median(ts) / len(a0):.0f} us/atom)", flush=True)
    out["peak_rss_GB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1048576
    out["set"] = SET
    (HERE / f"bench_{spec}_t{nt}{'' if SET == 'crystal' else '_' + SET}.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
