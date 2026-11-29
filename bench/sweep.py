"""Grid search over app.chords module constants:  python -m bench.sweep [--cached] TEMP=0.06,0.08 CHANGE_DOWN=0.1,0.3

--cached reuses stored features: use it when only analysis settings (not feature extraction) change."""
import itertools
import sys
import warnings
from pathlib import Path

import numpy as np

from app import chords
from bench.run import HERE, SCENARIOS, run_one

warnings.filterwarnings("ignore")
cached = "--cached" in sys.argv
args = [a for a in sys.argv[1:] if a != "--cached"]
grid = {k: [type(getattr(chords, k))(v) if not isinstance(getattr(chords, k), str) else v for v in vals.split(",")]
        for k, vals in (a.split("=") for a in args)}
print("  ".join(grid) + "   | " + " ".join(f"{s.name[:8]:>8}" for s in SCENARIOS) + " |  MEAN  root")
for combo in itertools.product(*grid.values()):
    for k, v in zip(grid, combo):
        setattr(chords, k, v)
    res = [run_one(sc, HERE / "out", False, fresh=not cached) for sc in SCENARIOS]
    ex = [r["exact"] * 100 for r in res]
    print("  ".join(f"{v!s:>{len(k)}}" for k, v in zip(grid, combo)) + "   | " + " ".join(f"{x:8.1f}" for x in ex)
          + f" | {np.mean(ex):5.1f} {np.mean([r['root'] for r in res]) * 100:5.1f}", flush=True)
