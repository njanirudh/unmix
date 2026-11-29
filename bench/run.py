"""Chord benchmark on synthetic songs.

    python -m bench.run            # score every scenario, compare with bench/baseline.json
    python -m bench.run --save     # ... and store the result as the new baseline
    python -m bench.run --only drive,bleed --regen

Metrics (sampled every 50 ms):
    exact   chord and type both right (N.C. counts as a chord)
    root    root right
    majmin  maj/7/maj7 -> maj, min/m7 -> min; frames whose truth is 5/sus are skipped
    seg     1 - max(over-, under-segmentation), MIREX-style directional Hamming distance
    key     detected key matches (tonic and major/minor); the relative major/minor scores 0.5
    +hint   exact accuracy gained by pinning two chords (one beat each) that were wrong
    s/min   feature extraction seconds per minute of audio
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np

from app import chords
from bench.synth import SCENARIOS, render

warnings.filterwarnings("ignore")
HERE = Path(__file__).parent
BASELINE = HERE / "baseline.json"
STEP = 0.05
MAJMIN = {"maj": "maj", "7": "maj", "maj7": "maj", "min": "min", "min7": "min"}


def _at(segs, x):
    for s in segs:
        if s["start"] <= x < s["end"]:
            return s["chord"]
    return "N"


def _pc(chord):
    return None if chord == "N" else chords.parse_chord(chord) % 12  # CHORDS is quality-major, root-minor


def _hamming(a, b):
    """Directional Hamming distance: share of `a` not covered by its best-matching segment in `b`."""
    total = a[-1]["end"] - a[0]["start"]
    miss = 0.0
    for s in a:
        best = max((min(s["end"], t["end"]) - max(s["start"], t["start"]) for t in b), default=0)
        miss += (s["end"] - s["start"]) - max(best, 0)
    return miss / total


def score(truth, segs):
    xs = np.arange(truth[0]["start"] + STEP / 2, truth[-1]["end"], STEP)
    pairs = [(_at(truth, x), _at(segs, x)) for x in xs]
    exact = np.mean([t == e for t, e in pairs])
    root = np.mean([_pc(t) == _pc(e) for t, e in pairs])
    mm = [(t, e) for t, e in pairs if t == "N" or t.split(":")[1] in MAJMIN]
    norm = lambda c: c if c == "N" else (f"{_pc(c)}:{MAJMIN.get(c.split(':')[1], 'x')}")
    majmin = np.mean([norm(t) == norm(e) for t, e in mm]) if mm else float("nan")
    seg = 1 - max(_hamming(truth, segs), _hamming(segs, truth))
    return {"exact": exact, "root": root, "majmin": majmin, "seg": seg}


def run_one(sc, out: Path, regen: bool, fresh: bool = True):
    """fresh=False reuses cached features (fine when only analysis settings change)."""
    d = out / sc.name
    if regen or not (d / "truth.json").exists():
        render(sc, d)
    truth = json.loads((d / "truth.json").read_text())
    if fresh:
        (d / chords.FEATURES).unlink(missing_ok=True)
    (d / chords.HINTS).unlink(missing_ok=True)
    t0 = time.time()
    chords.features(d)
    ft = time.time() - t0
    r = chords.analyse(d)
    res = score(truth["chords"], r["segments"])
    tonic, kind = truth["key"].split()
    t_pc, d_pc, d_major = chords.NOTES.index(tonic), r["scale_pcs"][0], r["key"].endswith("major")
    relative = (t_pc + (3 if kind == "minor" else -3)) % 12  # same notes, other tonic
    res["key"] = 1.0 if (d_pc == t_pc and d_major == (kind == "major")) else \
        0.5 if (d_pc == relative and d_major != (kind == "major")) else 0.0
    res["s/min"] = ft / (truth["chords"][-1]["end"] / 60)

    # Hint gain: pin one beat inside each of the first two wrongly detected chords.
    wrong = [t for t in truth["chords"] if _at(r["segments"], (t["start"] + t["end"]) / 2) != t["chord"]]
    if wrong:
        hints = [{"t": t["start"] + 0.25 * (t["end"] - t["start"]), "chord": t["chord"]} for t in wrong[:2]]
        chords.save_hints(d, hints)
        r2 = chords.analyse(d)
        res["+hint"] = score(truth["chords"], r2["segments"])["exact"] - res["exact"]
        (d / chords.HINTS).unlink(missing_ok=True)
    else:
        res["+hint"] = 0.0
    res["detected_key"] = r["key"]
    res["segments"] = len(r["segments"])
    res["truth_segments"] = len(truth["chords"])
    return res


COLS = [("exact", "%"), ("root", "%"), ("majmin", "%"), ("seg", "%"), ("key", "%"), ("+hint", "%"), ("s/min", "s")]


def fmt(v, kind):
    if v != v:  # nan
        return "-"
    return f"{v * 100:5.1f}" if kind == "%" else f"{v:5.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "out"))
    ap.add_argument("--only", default="")
    ap.add_argument("--regen", action="store_true")
    ap.add_argument("--save", action="store_true")
    a = ap.parse_args()
    only = set(filter(None, a.only.split(",")))
    base = json.loads(BASELINE.read_text()) if BASELINE.exists() else {}
    results = {}
    print(f"{'scenario':14}" + "".join(f"{c:>14}" for c, _ in COLS) + "   segs   key")
    for sc in SCENARIOS:
        if only and sc.name not in only:
            continue
        r = results[sc.name] = run_one(sc, Path(a.out), a.regen)
        cells = []
        for c, kind in COLS:
            cell = fmt(r[c], kind)
            b = base.get(sc.name, {}).get(c)
            if b is not None and c != "s/min" and r[c] == r[c] and b == b:
                delta = (r[c] - b) * 100
                cell += f" ({delta:+5.1f})" if abs(delta) >= 0.05 else "        "
            else:
                cell += "        "
            cells.append(f"{cell:>14}")
        print(f"{sc.name:14}" + "".join(cells) + f"  {r['segments']:3}/{r['truth_segments']:<3} {r['detected_key']}")
    keys = [c for c, k in COLS if k == "%"]
    mean = {c: float(np.nanmean([r[c] for r in results.values()])) for c in keys}
    line = "".join(f"{fmt(mean[c], '%'):>14}" for c in keys)
    print(f"{'MEAN':14}" + line)
    if a.save:
        merged = {**base, **{k: {c: v for c, v in r.items() if isinstance(v, float)} for k, r in results.items()}}
        BASELINE.write_text(json.dumps(merged, indent=1))
        print(f"saved {BASELINE}")


if __name__ == "__main__":
    main()
