"""Dec 1: analyze_elastic.py (item B: relaxed- and clamped-ion C_ij, VRH moduli, Young's modulus extrema) for the
other sets of the uMLIP paper.
  pbe   the PBE strain sets Mechanics/elastic/<name>_pbe (run_mech.py setup_pbe, PBE equilibrium cells)
        -> Mechanics/analysis/elastic_pbe.json (keys without the _pbe suffix)
  TAG   the 1:1 runs of a further uMLIP (MLIP_1to1/<TAG>/Mechanics, ms1to1.py elastic with MLIP=TAG), plus its
        GeO2 E(V) -> MLIP_1to1/<TAG>/Mechanics/analysis/elastic.json (the layout of MatterSim_1to1/Mechanics)
usage: python3 analyze_elastic_set.py pbe|mace|7net|orb [NAME ...]    (NAME: subset; default all available)
"""
import sys
import json
from pathlib import Path

import analyze_elastic as A

ROOT = Path("/home/rdettori/Projects/ET_Coatings")
PBE_NAMES = ["GeO2_P42mnm", "TiO2_I41amd", "Ta2O5_C2c"]       # the PBE leg has no quartz


def complete(d):
    return (d / "ref/result.json").exists() and len(list(d.glob("e[1-6]_*/result.json"))) >= 24


def main():
    which, sel = sys.argv[1], sys.argv[2:]
    if which == "pbe":
        here, base = A.HERE, sel or PBE_NAMES
        names = [n + "_pbe" for n in base if complete(here / "elastic" / (n + "_pbe"))]
        out = here / "analysis/elastic_pbe.json"
        res = A.main(names, here, out, extras=False)
        res = {k[:-4] if k.endswith("_pbe") else k: v for k, v in res.items()}
        res["_note"] = "PBE (GGA = PE) at the PBE equilibrium (VASP/ISIF3_PBE), same strains and settings as the PBEsol sets"
        out.write_text(json.dumps(res, indent=1, default=float))
    else:
        here = ROOT / "MLIP_1to1" / which / "Mechanics"
        names = [n for n in (sel or A.NAMES) if complete(here / "elastic" / n)]
        out = here / "analysis/elastic.json"
        A.main(names, here, out, extras=True)
    print(f"\nwrote {out} ({', '.join(names)})")


if __name__ == "__main__":
    main()
