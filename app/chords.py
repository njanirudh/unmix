"""Chord + key detection from the separated stems.

features(): guitar/bass/drums MP3s -> beat-synchronous chroma, cached in chroma.npz (slow part, seconds).
analyse():  chroma + user hints -> key, scale and a chord timeline via Viterbi (fast, milliseconds).

Plain DSP (librosa), no model weights. The guitar gives the chord colour, the bass helps pick the root,
the drums give the beat grid. Hints are {t, chord[, end]}: they pin those beats and pull every
similar-sounding beat in the song toward the same chord.
"""
import json
import subprocess
import threading
from pathlib import Path

import numpy as np

SR = 11025
HOP = 256  # ~23 ms
FEATURES = "chroma.npz"
HINTS = "hints.json"
FEATURES_VERSION = 5
GUITAR_PREF = 1.5  # guitar outweighs the 'other' stem by this much when both play
TEMP = 0.08     # emission sharpness: lower trusts the chroma more
P_CHANGE = 0.1  # per-beat chance the chord changes
HINT_TEMPLATE = 0.3  # per hint, how far a chord type's template moves toward how it sounds in this song (max 0.6)
# Score handicaps for richer chord types, so a plain triad wins a near tie.
PENALTY = {"maj": 0.0, "min": 0.0, "5": 0.01, "maj7": 0.02, "min7": 0.02, "7": 0.02, "sus2": 0.04, "sus4": 0.04}

NOTES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
_ALIASES = {"Db": 1, "D#": 3, "Gb": 6, "G#": 8, "A#": 10, "Cb": 11, "B#": 0, "E#": 5, "Fb": 4}

# quality -> (interval weights, display suffix)
QUALITIES = {
    "maj":  ({0: 1.0, 4: 0.8, 7: 0.9}, ""),
    "min":  ({0: 1.0, 3: 0.8, 7: 0.9}, "m"),
    "5":    ({0: 1.0, 7: 0.9}, "5"),
    "maj7": ({0: 1.0, 4: 0.8, 7: 0.9, 11: 0.6}, "maj7"),
    "min7": ({0: 1.0, 3: 0.8, 7: 0.9, 10: 0.6}, "m7"),
    "7":    ({0: 1.0, 4: 0.8, 7: 0.9, 10: 0.6}, "7"),
    "sus2": ({0: 1.0, 2: 0.7, 7: 0.9}, "sus2"),
    "sus4": ({0: 1.0, 5: 0.7, 7: 0.9}, "sus4"),
}
QUAL_NAMES = list(QUALITIES)

# Chord classes: 12 roots x qualities, then N (no chord) last.
CHORDS = [(r, q) for q in QUAL_NAMES for r in range(12)]
N_IDX = len(CHORDS)
N_STATES = N_IDX + 1

MODES = {  # name -> (intervals, is_major)
    "Ionian": ([0, 2, 4, 5, 7, 9, 11], True),
    "Lydian": ([0, 2, 4, 6, 7, 9, 11], True),
    "Mixolydian": ([0, 2, 4, 5, 7, 9, 10], True),
    "Aeolian": ([0, 2, 3, 5, 7, 8, 10], False),
    "Dorian": ([0, 2, 3, 5, 7, 9, 10], False),
    "Phrygian": ([0, 1, 3, 5, 7, 8, 10], False),
}
# Krumhansl-Kessler key profiles
KK_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
KK_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
ROMAN = ["I", "bII", "II", "bIII", "III", "IV", "#IV", "V", "bVI", "VI", "bVII", "VII"]


# ---------- chord names ----------

def chord_id(i: int) -> str:
    if i == N_IDX:
        return "N"
    r, q = CHORDS[i]
    return f"{NOTES[r]}:{q}"


def chord_label(i: int, names=NOTES) -> str:
    if i == N_IDX:
        return "N.C."
    r, q = CHORDS[i]
    return names[r] + QUALITIES[q][1]


_SHARPS = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
_FLATS = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]
_MODE_FROM_IONIAN = {"Ionian": 0, "Dorian": 2, "Phrygian": 4, "Lydian": 5, "Mixolydian": 7, "Aeolian": 9}


def spelling(tonic: int, mode: str) -> list[str]:
    """Note names for this key: scale notes spelled as the key signature says (sharps or flats),
    other notes keep the usual guitar spelling (C# Eb F# Ab Bb)."""
    ionian = (tonic - _MODE_FROM_IONIAN[mode]) % 12
    sig = _FLATS if ionian in (5, 10, 3, 8, 1) else _SHARPS
    scale = {(tonic + iv) % 12 for iv in MODES[mode][0]}
    return [sig[pc] if pc in scale else NOTES[pc] for pc in range(12)]


def _root(s: str) -> tuple[int, str]:
    for n in sorted(list(NOTES) + list(_ALIASES), key=len, reverse=True):
        if s.startswith(n):
            return (NOTES.index(n) if n in NOTES else _ALIASES[n]), s[len(n):]
    raise ValueError(f"Unknown chord root in {s!r}")


def parse_chord(s: str) -> int:
    """'E:min', 'Em', 'E5', 'Bbmaj7', 'F#m7', 'Asus4', 'N' -> class index."""
    s = (s or "").strip()
    if s.upper() in ("N", "N.C.", "NC"):
        return N_IDX
    s = s[0].upper() + s[1:] if s else s
    r, rest = _root(s)
    if rest.startswith(":"):
        q = rest[1:]
    else:
        by_suffix = {v[1]: k for k, v in QUALITIES.items()}
        by_suffix.update({"M": "maj", "maj": "maj", "min": "min", "-": "min", "min7": "min7", "-7": "min7",
                          "M7": "maj7", "sus": "sus4"})
        if rest not in by_suffix:
            raise ValueError(f"Unknown chord type in {s!r}")
        q = by_suffix[rest]
    if q not in QUALITIES:
        raise ValueError(f"Unknown chord type {q!r}")
    return CHORDS.index((r, q))


def _tones(i: int) -> set[int]:
    if i == N_IDX:
        return set()
    r, q = CHORDS[i]
    return {(r + iv) % 12 for iv in QUALITIES[q][0]}


# ---------- features (slow, cached) ----------

BPO = 36           # CQT bins per octave (3 per semitone)
CQT_OCTAVES = 5


def _load(path: Path) -> np.ndarray:
    proc = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"],
                          capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Could not decode {path.name}")
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def _rms(y):
    return float(np.sqrt(np.mean(y.astype(np.float64) ** 2))) if y.size else 0.0


_locks: dict[str, threading.Lock] = {}
_locks_guard = threading.Lock()


def features(job_dir: Path) -> dict:
    """Beat-synchronous guitar + bass chroma, cached. A few seconds per minute of audio."""
    with _locks_guard:
        lock = _locks.setdefault(str(job_dir), threading.Lock())
    with lock:  # the worker and a first page load may ask at the same time
        return _features(job_dir)


def _features(job_dir: Path) -> dict:
    path = job_dir / FEATURES
    if path.exists():
        with np.load(path) as z:
            if int(z["version"]) == FEATURES_VERSION:
                return {k: z[k] for k in z.files}
    import librosa  # heavy import, only when needed

    g = _load(job_dir / "guitar.mp3")
    b = _load(job_dir / "bass.mp3")
    d = _load(job_dir / "drums.mp3")
    # keys, piano, synths and extra guitars: carries the harmony where the guitar rests
    o = _load(job_dir / "other.mp3") if (job_dir / "other.mp3").exists() else np.zeros_like(g)
    n = min(len(g), len(b), len(d), len(o))
    g, b, d, o = g[:n], b[:n], d[:n], o[:n]
    duration = n / SR

    # Beat grid from the drums (or the guitar, if there are hardly any drums).
    use_drums = _rms(d) > 0.15 * max(_rms(g), 1e-6)
    oenv = librosa.onset.onset_strength(y=d if use_drums else g, sr=SR, hop_length=HOP)
    tempo, beats = librosa.beat.beat_track(onset_envelope=oenv, sr=SR, hop_length=HOP, units="frames")
    tempo = float(np.atleast_1d(tempo)[0])
    n_frames = 1 + n // HOP
    if len(beats) < 8:  # no usable beat: fixed half-second grid
        beats = np.arange(0, n_frames, int(0.5 * SR / HOP))
        tempo = 0.0
    else:  # the tracker trims the intro/outro; continue the grid at the median spacing
        step = float(np.median(np.diff(beats)))
        head = np.arange(beats[0] - step, -step / 2, -step)[::-1]
        tail = np.arange(beats[-1] + step, n_frames - step / 2, step)
        beats = np.round(np.r_[head, beats, tail]).astype(int)
        beats = beats[(beats >= 0) & (beats < n_frames)]
        # The tracker lands up to ~100 ms after the hit. Snap each beat to the nearest onset
        # (backtracked to where the hit starts) within a quarter beat, so chord boundaries line up.
        ons = librosa.onset.onset_detect(onset_envelope=oenv, sr=SR, hop_length=HOP, backtrack=True,
                                         energy=oenv)
        if len(ons):
            j = np.clip(np.searchsorted(ons, beats), 1, len(ons) - 1)
            near = np.where(np.abs(ons[j - 1] - beats) <= np.abs(ons[j] - beats), ons[j - 1], ons[j])
            ok = np.abs(near - beats) <= step / 4
            beats = np.unique(np.where(ok, near, beats))
    bounds = librosa.util.fix_frames(beats, x_min=0, x_max=n_frames)
    beat_times = librosa.frames_to_time(beats, sr=SR, hop_length=HOP)

    # Chroma: harmonic part of the guitar from C2 up, the bass from C1 for three octaves.
    # Harmonic/percussive split on the CQT (not the STFT): pick attacks out, ~10x cheaper.
    tuning = float(librosa.estimate_tuning(y=g, sr=SR))
    C = np.abs(librosa.cqt(g, sr=SR, hop_length=HOP, fmin=librosa.note_to_hz("C2"), n_bins=CQT_OCTAVES * BPO,
                           bins_per_octave=BPO, tuning=tuning))
    C, _ = librosa.decompose.hpss(C, kernel_size=(31, 9), margin=2.0)
    cg = librosa.feature.chroma_cqt(C=C, sr=SR, hop_length=HOP, norm=None, bins_per_octave=BPO)
    Co = np.abs(librosa.cqt(o, sr=SR, hop_length=HOP, fmin=librosa.note_to_hz("C2"), n_bins=CQT_OCTAVES * BPO,
                            bins_per_octave=BPO, tuning=tuning))
    co = librosa.feature.chroma_cqt(C=librosa.decompose.hpss(Co, kernel_size=(31, 9), margin=2.0)[0] if o.any() else Co,
                                    sr=SR, hop_length=HOP, norm=None, bins_per_octave=BPO)
    cb = librosa.feature.chroma_cqt(y=b, sr=SR, hop_length=HOP, tuning=tuning, norm=None,
                                    fmin=librosa.note_to_hz("C1"), n_octaves=3, bins_per_octave=36)
    m = min(cg.shape[1], cb.shape[1], co.shape[1])
    bounds = bounds[bounds <= m]
    if bounds[-1] != m:
        bounds = np.append(bounds, m)
    cg = librosa.util.sync(cg[:, :m], bounds, aggregate=np.median, pad=False)
    cb = librosa.util.sync(cb[:, :m], bounds, aggregate=np.median, pad=False)
    co = librosa.util.sync(co[:, :m], bounds, aggregate=np.median, pad=False)
    eg = librosa.util.sync(librosa.feature.rms(y=g, hop_length=HOP)[:, :m], bounds, aggregate=np.mean, pad=False)[0]
    eo = librosa.util.sync(librosa.feature.rms(y=o, hop_length=HOP)[:, :m], bounds, aggregate=np.mean, pad=False)[0]
    eb = librosa.util.sync(librosa.feature.rms(y=b, hop_length=HOP)[:, :m], bounds, aggregate=np.mean, pad=False)[0]

    # Bar phase: which of every 4 beats has the most kick + chord change.
    kick = librosa.onset.onset_strength(y=d, sr=SR, hop_length=HOP, fmax=150, n_mels=64) if use_drums else oenv
    beat_kick = kick[np.minimum(beats, len(kick) - 1)]
    cn = cg / (np.linalg.norm(cg, axis=0, keepdims=True) + 1e-9)
    change = np.r_[0.0, 1 - np.sum(cn[:, 1:] * cn[:, :-1], axis=0)]
    seg_of_beat = np.searchsorted(bounds, beats, side="right") - 1  # chroma segment starting at each beat
    change = change[np.clip(seg_of_beat, 0, len(change) - 1)]
    score = beat_kick / (beat_kick.max() + 1e-9) + change / (change.max() + 1e-9)
    phase = int(np.argmax([score[p::4].mean() if len(score[p::4]) else 0 for p in range(4)])) if tempo else 0

    times = librosa.frames_to_time(bounds, sr=SR, hop_length=HOP)
    times[-1] = duration
    feats = {"version": np.array(FEATURES_VERSION), "times": times, "beats": beat_times, "cg": cg, "cb": cb, "co": co, "eg": eg, "eb": eb, "eo": eo,
             "tempo": np.array(tempo), "phase": np.array(phase), "tuning": np.array(tuning),
             "duration": np.array(duration)}
    tmp = path.with_name("chroma.tmp.npz")
    np.savez_compressed(tmp, **feats)
    tmp.replace(path)
    return feats


# ---------- hints ----------

def load_hints(job_dir: Path) -> list[dict]:
    p = job_dir / HINTS
    try:
        return json.loads(p.read_text()) if p.exists() else []
    except Exception:  # noqa: BLE001
        return []


def save_hints(job_dir: Path, hints: list[dict]) -> list[dict]:
    clean = []
    for h in hints:
        t = float(h["t"])
        idx = parse_chord(str(h["chord"]))  # raises ValueError on bad input
        item = {"t": round(max(t, 0.0), 3), "chord": chord_id(idx)}
        if h.get("end") is not None and float(h["end"]) > t:
            item["end"] = round(float(h["end"]), 3)
        clean.append(item)
    clean.sort(key=lambda x: x["t"])
    tmp = job_dir / (HINTS + ".tmp")
    tmp.write_text(json.dumps(clean))
    tmp.replace(job_dir / HINTS)
    return clean


# ---------- key ----------

def _key(profile: np.ndarray, hint_idx: list[int]) -> tuple[int, str]:
    """Best tonic and mode for a 12-bin pitch-class profile, nudged by the hinted chords."""
    best = (-np.inf, 0, "Aeolian")
    for tonic in range(12):
        rolled = np.roll(profile, -tonic)
        for major, kk in ((True, KK_MAJOR), (False, KK_MINOR)):
            score = np.corrcoef(rolled, kk)[0, 1]
            if hint_idx:
                scale = {(tonic + iv) % 12 for iv in MODES["Ionian" if major else "Aeolian"][0]}
                score += 0.25 * np.mean([_tones(i) <= scale for i in hint_idx if i != N_IDX] or [0])
            if score > best[0]:
                best = (score, tonic, major)
    _, tonic, major = best
    p = np.roll(profile, -tonic)
    # Modal colour: compare the competing scale degrees.
    if major:
        mode = "Mixolydian" if p[10] > 1.1 * p[11] else "Lydian" if p[6] > 1.1 * p[5] else "Ionian"
    else:
        mode = "Phrygian" if p[1] > 1.1 * p[2] else "Dorian" if p[9] > 1.1 * p[8] else "Aeolian"
    return tonic, mode


def _roman(i: int, tonic: int, scale: set[int]) -> str:
    if i == N_IDX:
        return ""
    r, q = CHORDS[i]
    num = ROMAN[(r - tonic) % 12]
    # Chords without a third (5, sus) take the case of the key's own triad on that degree.
    minor = q in ("min", "min7") or (q in ("5", "sus2", "sus4") and (r + 3) % 12 in scale and (r + 4) % 12 not in scale)
    if minor:
        num = num.replace("I", "i").replace("V", "v")
    return num + {"maj": "", "min": "", "5": "5", "maj7": "maj7", "min7": "7", "7": "7",
                  "sus2": "sus2", "sus4": "sus4"}[q]


# ---------- decoding ----------

def _templates() -> np.ndarray:
    T = np.zeros((N_IDX, 12))
    for i, (r, q) in enumerate(CHORDS):
        for iv, w in QUALITIES[q][0].items():
            T[i, (r + iv) % 12] = w
    return T / np.linalg.norm(T, axis=1, keepdims=True)


_T = _templates()
_ROOTS = np.array([r for r, _ in CHORDS])


def _song_templates(cgn: np.ndarray, hints: list[dict], times: np.ndarray) -> np.ndarray:
    """Templates adapted to this song. A hinted chord shows how its type really sounds here
    (voicing, overtones, bleed); that shape, moved to every root, is blended into the generic template,
    so one hinted Em helps every minor chord in the song."""
    T = _T.copy()
    if not HINT_TEMPLATE:
        return T
    seen: dict[str, list[np.ndarray]] = {}
    for h in hints:
        i = parse_chord(h["chord"])
        if i == N_IDX:
            continue
        end = h.get("end", h["t"])
        bs = np.nonzero((times[1:] > h["t"]) & (times[:-1] <= end))[0]
        if bs.size:
            r, q = CHORDS[i]
            seen.setdefault(q, []).append(np.roll(cgn[:, bs].mean(1), -r))  # as if rooted on C
    for q, shapes in seen.items():
        a = min(0.6, HINT_TEMPLATE * len(shapes))
        shape = np.mean(shapes, 0)
        shape /= np.linalg.norm(shape) + 1e-9
        for i, (r, qq) in enumerate(CHORDS):
            if qq == q:
                t = (1 - a) * _T[i] + a * np.roll(shape, r)
                T[i] = t / np.linalg.norm(t)
    return T


def _unit(x):
    return x / (np.linalg.norm(x, axis=0, keepdims=True) + 1e-9)


def _viterbi(log_e: np.ndarray, log_move: np.ndarray, p_change: np.ndarray) -> np.ndarray:
    """log_move[i, j]: log share of chord j among the chords a change from i goes to (diagonal -inf).
    p_change[t]: chance that the chord changes going into beat t."""
    S, B = log_e.shape
    delta = log_e[:, 0].copy()
    back = np.zeros((S, B), dtype=np.int32)
    states = np.arange(S)
    for t in range(1, B):
        cand = delta[:, None] + log_move + np.log(p_change[t])  # from i to j
        best = np.argmax(cand, axis=0)
        move = cand[best, states]
        stay = delta + np.log(1 - p_change[t])
        back[:, t] = np.where(stay >= move, states, best)
        delta = np.maximum(stay, move) + log_e[:, t]
    path = np.zeros(B, dtype=np.int32)
    path[-1] = int(np.argmax(delta))
    for t in range(B - 1, 0, -1):
        path[t - 1] = back[path[t], t]
    return path


def analyse(job_dir: Path) -> dict:
    f = features(job_dir)
    hints = load_hints(job_dir)
    times, cb, eb = f["times"], f["cb"], f["eb"]
    B = f["cg"].shape[1]
    unit = _unit

    # Harmony per beat: guitar and 'other' stem mixed by how loud each is, guitar preferred.
    wg, wo = GUITAR_PREF * f["eg"], f["eo"]
    cgn = unit((wg * unit(f["cg"]) + wo * unit(f["co"])) / (wg + wo + 1e-9))
    eg = wg + wo
    cbn = cb / (cb.max(axis=0, keepdims=True) + 1e-9)
    loud = eg / (np.median(eg[eg > 0]) if np.any(eg > 0) else 1.0)
    bass_on = np.clip(eb / (np.median(eb[eb > 0]) + 1e-9) if np.any(eb > 0) else np.zeros(B), 0, 1)

    # Emission scores: template match + bass root, minus complexity; N wins when the harmony is quiet.
    penalty = np.array([PENALTY[q] for _, q in CHORDS])
    sim = _song_templates(cgn, hints, times) @ cgn - penalty[:, None] + 0.12 * bass_on[None, :] * cbn[_ROOTS, :]
    s_n = np.where(loud < 0.12, 1.2, 0.35)
    scores = np.vstack([sim, s_n[None, :]])

    hint_idx = [parse_chord(h["chord"]) for h in hints]
    hint_beats = []
    for h, idx in zip(hints, hint_idx):
        end = h.get("end", h["t"])
        bs = np.nonzero((times[1:] > h["t"]) & (times[:-1] <= end))[0]
        if bs.size:
            hint_beats.append((bs, idx))

    # Key from loudness-weighted chroma (guitar + bass).
    w = np.clip(loud, 0, 3)
    profile = (cgn * w).sum(1) + 0.5 * (cbn * w * bass_on).sum(1)
    tonic, mode = _key(profile, hint_idx)
    scale = {(tonic + iv) % 12 for iv in MODES[mode][0]}
    in_key = np.array([_tones(i) <= scale for i in range(N_IDX)] + [True])
    names = spelling(tonic, mode)

    # Hints teach the song: beats that sound like a hinted beat lean toward that chord.
    for bs, idx in hint_beats:
        ref = cgn[:, bs].mean(1)
        ref /= np.linalg.norm(ref) + 1e-9
        likeness = ref @ cgn
        scores[idx] += 0.25 * np.clip((likeness - 0.92) / 0.06, 0, 1)

    log_e = (scores - scores.max(0, keepdims=True)) / TEMP
    log_e += np.where(in_key, 0.0, -1.0)[:, None]  # mild prior toward the key
    for bs, idx in hint_beats:  # pinned
        log_e[:, bs] = -1e4
        log_e[idx, bs] = 0.0

    # Transitions: chords tend to last, and changes go mostly to in-key chords.
    target = np.where(in_key, 3.0, 1.0)
    move = np.tile(target, (N_STATES, 1))
    np.fill_diagonal(move, 0)
    with np.errstate(divide="ignore"):
        log_move = np.log(move / move.sum(1, keepdims=True))
    path = _viterbi(log_e, log_move, np.full(B, P_CHANGE))

    # Confidence per beat: softmax share of the chosen chord.
    post = np.exp(log_e - log_e.max(0, keepdims=True))
    post /= post.sum(0, keepdims=True)
    conf = post[path, np.arange(B)]

    pinned = np.zeros(B, dtype=bool)
    for bs, _ in hint_beats:
        pinned[bs] = True

    segments = []
    start = 0
    for t in range(1, B + 1):
        if t == B or path[t] != path[start]:
            i = int(path[start])
            segments.append({
                "start": round(float(times[start]), 3), "end": round(float(times[t]), 3),
                "chord": chord_id(i), "label": chord_label(i, names), "roman": _roman(i, tonic, scale),
                "degree": (sorted(scale, key=lambda x: (x - tonic) % 12).index(CHORDS[i][0]) + 1
                           if i != N_IDX and CHORDS[i][0] in scale else None),
                "in_key": bool(in_key[i]), "tones": sorted(_tones(i)),
                "conf": round(float(conf[start:t].mean()), 2), "hinted": bool(pinned[start:t].any()),
            })
            start = t

    order = [(tonic + iv) % 12 for iv in MODES[mode][0]]
    major = MODES[mode][1]
    pent = [(tonic + iv) % 12 for iv in ([0, 2, 4, 7, 9] if major else [0, 3, 5, 7, 10])]
    phase = int(f["phase"])
    beat_times = [round(float(x), 3) for x in f["beats"]] if float(f["tempo"]) else []
    return {
        "key": f"{names[tonic]} {'major' if major else 'minor'}", "tonic": names[tonic], "mode": mode,
        "scale": [names[p] for p in order], "scale_pcs": order,
        "pentatonic": {"name": f"{names[tonic]} {'major' if major else 'minor'} pentatonic",
                       "notes": [names[p] for p in pent]},
        "tempo": round(float(f["tempo"]), 1), "tuning_cents": round(float(f["tuning"]) * 100),
        "duration": round(float(f["duration"]), 3),
        "beats": beat_times, "bars": beat_times[phase::4],
        "energy": {"t": [round(float(x), 3) for x in times[:-1]],
                   "v": [round(float(x), 2) for x in np.clip(eg / (np.percentile(eg, 95) + 1e-9), 0, 1)]},
        "segments": segments, "hints": hints,
        "names": names, "notes": NOTES, "qualities": [{"id": q, "suffix": QUALITIES[q][1]} for q in QUAL_NAMES],
    }
