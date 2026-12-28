"""Append random configurations to a structure's set (originals unchanged, new seed).

Usage: python3 extend_random.py NAME N_TOTAL [--mag A] [--pairs]
  --mag A   per-atom displacement of the new configurations (default run_cubic.RAND_MAG, 0.04 A)
  --pairs   new configurations as +u/-u pairs on consecutive tags. Forces are
            F(u) = -Phi2 u - 1/2 Phi3 uu - 1/6 Phi4 uuu + ..., so in the least-squares normal
            equations a pair's FC2 (odd) and FC3 (even) columns are orthogonal: FC3 is decoupled
            from FC2 and the odd quartic part of the forces cannot leak into it (it lands in FC2).
            This allows a larger amplitude, i.e. more FC3 signal (~u^2) per configuration.
No flags: identical to the earlier version (same seed rule, RAND_MAG, unpaired).
Processes of run_cubic.py that already started on NAME keep their job list: if the queue has
already reached NAME, start a new run_cubic.py NAME process to compute the added configurations.
"""
import sys
import json
import argparse
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import run_cubic as C

p = argparse.ArgumentParser()
p.add_argument("name")
p.add_argument("n_total", type=int)
p.add_argument("--mag", type=float, default=C.RAND_MAG)
p.add_argument("--pairs", action="store_true")
a = p.parse_args()

w = C.HERE / a.name
info = json.loads((w / "setup.json").read_text())
u = np.load(w / "random_disp.npy"); n0 = len(u)
assert a.n_total > n0 and info["n_random"] == n0
n_new = a.n_total - n0
assert not a.pairs or n_new % 2 == 0, "--pairs needs an even number of new configurations"
seed = C.SEED + 1000 * n0
rng = np.random.default_rng(seed)
extra = rng.normal(size=(n_new // 2 if a.pairs else n_new, info["nat"], 3))
extra *= a.mag / np.linalg.norm(extra, axis=2, keepdims=True)
if a.pairs:
    extra = np.stack([extra, -extra], axis=1).reshape(n_new, info["nat"], 3)
np.save(w / "random_disp.npy", np.concatenate([u, extra]))
info["n_random"] = a.n_total
# [first, total, seed] as before; [first, total, seed, mag, pairs] when not the default kind
rec = [n0, a.n_total, seed] if (a.mag == C.RAND_MAG and not a.pairs) else [n0, a.n_total, seed, a.mag, a.pairs]
info.setdefault("extensions", []).append(rec)
(w / "setup.json").write_text(json.dumps(info, indent=1))
print(f"{a.name}: random configs {n0} -> {a.n_total} ({a.mag} A{', +/-u pairs' if a.pairs else ''})")
