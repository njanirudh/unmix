"""Synthetic songs with known chords, rendered as the five stems Demucs would give us.

Each scenario stresses one weakness of chord detection on separated stems (distortion, bleed,
downtuning, fast changes, quiet guitar, repeated song form, rich chords with inversions).
Everything is seeded, so the benchmark is repeatable.
"""
import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

SR = 44100
NOTES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
QUAL = {"maj": [0, 4, 7], "min": [0, 3, 7], "5": [0, 7], "7": [0, 4, 7, 10], "min7": [0, 3, 7, 10],
        "maj7": [0, 4, 7, 11], "sus2": [0, 2, 7], "sus4": [0, 5, 7]}


@dataclass
class Chord:
    root: str
    qual: str
    beats: float
    bass: int = 0  # interval of the bass note above the root (inversions)


@dataclass
class Scenario:
    name: str
    bpm: float
    key: str  # e.g. "E minor"
    prog: list
    drive: float = 0.0        # 0 clean .. ~6 heavy
    chug: bool = False        # 8th-note palm-muted chugs instead of strums
    bleed: float = 0.0        # fraction of other stems leaking into the guitar stem
    detune: float = 0.0       # semitones (e.g. -1.2 for Eb standard plus drift)
    quiet: tuple = ()         # (start_beat, end_beat) where the guitar rests and keys play
    keys_level: float = 0.0   # keys in the "other" stem everywhere (besides the quiet part)
    extra: dict = field(default_factory=dict)


def _p(spec: str, beats=4):
    """'Em C G D' -> chords of `beats` beats each. 'E5:2' sets beats per chord; 'C/E' gives a bass note."""
    out = []
    for tok in spec.split():
        b = beats
        if ":" in tok and tok.rsplit(":", 1)[1].replace(".", "").isdigit():
            tok, b = tok.rsplit(":", 1)
            b = float(b)
        bass = 0
        if "/" in tok:
            tok, bn = tok.split("/")
        else:
            bn = None
        root = tok[:2] if len(tok) > 1 and tok[1] in "#b" else tok[:1]
        rest = tok[len(root):]
        qual = {"": "maj", "m": "min", "5": "5", "7": "7", "m7": "min7", "maj7": "maj7", "sus2": "sus2", "sus4": "sus4"}[rest]
        root = {"Db": "C#", "D#": "Eb", "Gb": "F#", "G#": "Ab", "A#": "Bb"}.get(root, root)
        if bn:
            bass = (NOTES.index(bn) - NOTES.index(root)) % 12
        out.append(Chord(root, qual, b, bass))
    return out


SCENARIOS = [
    Scenario("clean", 100, "G major", _p("G D Em C " * 2 + "Am C D G", 8)),
    Scenario("drive", 140, "E minor", _p("E5 G5 A5 C5 " * 2 + "E5 D5 C5 B5 Em C D B7", 8), drive=6, chug=True),
    Scenario("bleed", 110, "A minor", _p("Am F C G " * 3, 8), drive=2, bleed=0.25, keys_level=0.5),
    Scenario("downtuned", 120, "E minor", _p("Em C G D " * 2 + "E5 G5 A5 C5", 8), drive=4, detune=-1.2),
    Scenario("fast", 128, "D major", _p("D:2 A:2 Bm:2 G:2 " * 4 + "D:3 A:1 Bm:3 G:1 " * 2, 4), drive=1.5),
    Scenario("quiet_guitar", 96, "C major", _p("C Am F G " * 4, 8), drive=1, quiet=(32, 64), keys_level=0.0),
    Scenario("song_form", 116, "A minor",
             _p(("Am F C G " * 2 + "F G C Am " * 2) * 2 + "Dm F G E7", 4), drive=2.5, bleed=0.1, keys_level=0.3),
    Scenario("rich", 90, "C major", _p("Cmaj7 Am7 Dm7 G7 Cmaj7/E Fmaj7 Dsus4 D G7/B Asus2 Am7 Fmaj7 G7", 8)),
]


# ---------- synthesis ----------

def _hz(midi):
    return 440.0 * 2 ** ((midi - 69) / 12)


def _lowpass(x, cutoff):
    a = np.exp(-2 * np.pi * cutoff / SR)
    from scipy.signal import lfilter
    return lfilter([1 - a], [1, -a], x)


def _saw(f, n, rng):
    t = np.arange(n) / SR
    ph = rng.uniform(0, 1)
    return 2 * ((t * f + ph) % 1) - 1


def _voicing(root_pc, qual, lo=40, hi=67):
    """Guitar-like voicing: root low (E2..D#3), then chord tones stacked up to ~6 strings."""
    base = lo + ((root_pc - lo) % 12)
    if qual == "5":
        return [base, base + 7, base + 12]
    ivs = QUAL[qual]
    notes, m = [base], base
    order = ivs[1:] + [12 + i for i in ivs] + [24 + i for i in ivs]
    for iv in order:
        if base + iv > m and base + iv <= hi and len(notes) < 6:
            notes.append(base + iv)
            m = base + iv
    return notes


def _strum(notes, n, beat_n, rng, drive, chug, detune):
    sig = np.zeros(n)
    step = beat_n // 2 if chug else beat_n
    t = np.arange(n)
    for k, m in enumerate(notes):
        f = _hz(m + detune) * (1 + rng.normal(0, 0.0008))
        v = _saw(f, n, rng)
        delay = int((0.008 * k) * SR) if not chug else 0
        env_t = (t - delay) % step
        decay = 0.12 if chug else 0.9
        env = np.exp(-env_t / (decay * SR)) * (t >= delay)
        sig += v * env
    sig = _lowpass(sig, 1800 if chug else 3500)
    if drive:
        sig = np.tanh(drive * sig / max(1.0, len(notes) ** 0.5)) / np.tanh(drive)
    else:
        sig = sig / len(notes)
    return sig


def _bass(pc, n, beat_n, detune):
    m = 28 + ((pc - 28) % 12)  # E1..D#2
    t = np.arange(n) / SR
    f = _hz(m + detune)
    env = np.exp(-((np.arange(n) % beat_n) / SR) / 0.5)
    return (np.sin(2 * np.pi * f * t) + 0.35 * np.sin(4 * np.pi * f * t)) * env


def _keys(root_pc, qual, n, detune):
    t = np.arange(n) / SR
    out = np.zeros(n)
    for iv in QUAL[qual] if qual != "5" else [0, 7, 12]:
        m = 60 + ((root_pc + iv - 60) % 12)
        f = _hz(m + detune)
        out += np.sin(2 * np.pi * f * t) + 0.3 * np.sin(4 * np.pi * f * t) + 0.1 * np.sin(6 * np.pi * f * t)
    att = np.minimum(1, t / 0.03)
    return out * att * np.exp(-t / 3.0) / 3


def _drums(n, beat_n, rng):
    d = np.zeros(n)
    L = int(0.15 * SR)
    tt = np.arange(L) / SR
    kick = np.sin(2 * np.pi * 55 * tt * (1 + 2 * np.exp(-tt * 30))) * np.exp(-tt * 25)
    for b in range(0, n, beat_n):
        beat_no = (b // beat_n) % 4
        seg = slice(b, min(n, b + L))
        ln = seg.stop - seg.start
        if beat_no in (0, 2):
            d[seg] += 0.9 * kick[:ln]
        else:
            d[seg] += 0.5 * rng.normal(0, 1, L)[:ln] * np.exp(-tt[:ln] * 30)
        h = b + beat_n // 2  # off-beat hat
        if h < n:
            hl = min(n - h, int(0.03 * SR))
            d[h:h + hl] += 0.15 * rng.normal(0, 1, hl)
    return d


def _vocals(chords, beat_n, total, rng, detune):
    """A simple sung line on chord tones, so bleed adds plausible pitched content."""
    out = np.zeros(total)
    pos = 0
    for c in chords:
        n = int(c.beats * beat_n)
        pc = NOTES.index(c.root)
        for b in range(int(c.beats)):
            iv = rng.choice(QUAL[c.qual] if c.qual != "5" else [0, 7])
            m = 64 + ((pc + iv - 64) % 12)
            s, L = pos + b * beat_n, beat_n
            if s + L > total:
                break
            t = np.arange(L) / SR
            f = _hz(m + detune) * (1 + 0.006 * np.sin(2 * np.pi * 5.5 * t))
            out[s:s + L] += np.sin(2 * np.pi * np.cumsum(f) / SR) * np.minimum(1, t / 0.05) * np.exp(-t / 1.5)
        pos += n
    return out


def render(sc: Scenario, out: Path):
    rng = np.random.default_rng(sum(map(ord, sc.name)))  # stable across runs (hash() is salted)
    beat_n = int(round(60 / sc.bpm * SR))
    total = int(sum(c.beats for c in sc.prog) * beat_n)
    g, b, o = np.zeros(total), np.zeros(total), np.zeros(total)
    truth, pos, beat_pos = [], 0, 0.0
    shift = int(np.floor(sc.detune + 0.5))  # concert-pitch label shift
    for c in sc.prog:
        n = int(c.beats * beat_n)
        pc = NOTES.index(c.root)
        quiet = sc.quiet and sc.quiet[0] <= beat_pos < sc.quiet[1]
        if not quiet:
            g[pos:pos + n] += _strum(_voicing(pc, c.qual), n, beat_n, rng, sc.drive, sc.chug, sc.detune)
        if quiet or sc.keys_level:
            o[pos:pos + n] += (1.0 if quiet else sc.keys_level) * _keys(pc, c.qual, n, sc.detune)
        b[pos:pos + n] += _bass((pc + c.bass) % 12, n, beat_n, sc.detune)
        truth.append({"start": pos / SR, "end": (pos + n) / SR, "chord": f"{NOTES[(pc + shift) % 12]}:{c.qual}"})
        pos += n
        beat_pos += c.beats
    d = _drums(total, beat_n, rng)
    v = _vocals(sc.prog, beat_n, total, rng, sc.detune) * 0.5
    if sc.bleed:
        g = g + sc.bleed * (0.6 * v / (np.abs(v).max() + 1e-9) + 0.4 * b / (np.abs(b).max() + 1e-9)
                            + 0.3 * d / (np.abs(d).max() + 1e-9)) * np.abs(g).max()
    out.mkdir(parents=True, exist_ok=True)
    for name, x in (("guitar", g), ("bass", b), ("drums", d), ("other", o), ("vocals", v)):
        peak = np.abs(x).max()
        x = (x / peak * 0.8 if peak > 0 else x).astype(np.float32)
        x = np.stack([x, x], 1)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ac", "2", "-ar", str(SR), "-i", "-",
                        "-b:a", "192k", str(out / f"{name}.mp3")], input=x.tobytes(), check=True)
    tonic, kind = sc.key.split()
    key = f"{NOTES[(NOTES.index(tonic) + shift) % 12]} {kind}"
    (out / "truth.json").write_text(json.dumps({"chords": truth, "key": key, "bpm": sc.bpm}))
    for f in ("chroma.npz", "hints.json"):
        (out / f).unlink(missing_ok=True)
