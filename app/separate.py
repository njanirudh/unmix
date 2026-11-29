"""Demucs htdemucs_6s wrapper: audio file -> 5 MP3 stems."""
import json
import os
import subprocess
import types
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import demucs.apply
from demucs.apply import apply_model
from demucs.pretrained import get_model

SR = 44100
STEMS = ["vocals", "guitar", "bass", "drums", "other"]
PRESETS = {
    "fast": {"shifts": 1, "overlap": 0.25},
    "quality": {"shifts": 3, "overlap": 0.5},
}

torch.set_num_threads(os.cpu_count() or 4)
_model = None


def load_model():
    global _model
    if _model is None:
        _model = get_model("htdemucs_6s")
        _model.eval()
    return _model


def decode(path: Path, sr: int = SR, channels: int = 2) -> torch.Tensor:
    """Decode any audio file to a float32 tensor [channels, T] via ffmpeg."""
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", str(channels), "-ar", str(sr), "-"],
        capture_output=True,
    )
    if proc.returncode != 0 or not proc.stdout:
        raise ValueError("Not a valid audio file (ffmpeg could not decode it)")
    audio = np.frombuffer(proc.stdout, dtype=np.float32).reshape(-1, channels).T.copy()
    return torch.from_numpy(audio)


PEAK_BINS = 400


def _rms_bins(wav: torch.Tensor, bins: int) -> torch.Tensor:
    x = wav.float().pow(2).mean(0)
    if x.shape[-1] < bins:
        x = torch.nn.functional.pad(x, (0, bins - x.shape[-1]))
    per = x.shape[-1] // bins
    return x[: per * bins].reshape(bins, per).mean(1).sqrt()


def write_peaks(stems: dict[str, torch.Tensor], out: Path):
    """Waveform overview for the UI: RMS per bin, scaled so the loudest stem peaks at 1."""
    rms = {n: _rms_bins(w, PEAK_BINS) for n, w in stems.items()}
    top = max((float(v.max()) for v in rms.values()), default=0.0) or 1.0
    data = {"bins": PEAK_BINS, "stems": {n: [round(float(x) / top, 3) for x in v] for n, v in rms.items()}}
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(out)


def encode_mp3(wav: torch.Tensor, out: Path):
    peak = wav.abs().max().item()
    if peak > 0.99:  # same as demucs "rescale" clip mode
        wav = wav / peak * 0.99
    data = wav.T.contiguous().numpy().astype(np.float32).tobytes()
    proc = subprocess.run(
        ["ffmpeg", "-v", "error", "-y", "-f", "f32le", "-ac", "2", "-ar", str(SR), "-i", "-",
         "-codec:a", "libmp3lame", "-b:a", "320k", str(out)],
        input=data, capture_output=True,
    )
    if proc.returncode != 0:
        raise RuntimeError("MP3 encode failed: " + proc.stderr.decode(errors="ignore")[-300:])


def _progress_patch(cb, shifts):
    """demucs.apply wraps chunk futures in tqdm.tqdm when progress=True; hook it for progress.
    With shifts>1 apply_model recurses once per shift, so we count calls."""
    state = {"call": 0}

    def tq(iterable, **_):
        idx = state["call"]
        state["call"] += 1
        items = list(iterable)
        n = max(len(items), 1)
        for i, item in enumerate(items):
            yield item
            cb(min((idx + (i + 1) / n) / shifts, 1.0))

    return types.SimpleNamespace(tqdm=tq)


def separate(src: Path, out_dir: Path, preset: str = "fast", progress_cb=lambda p: None) -> list[str]:
    model = load_model()
    opts = PRESETS.get(preset, PRESETS["fast"])
    wav = decode(src)

    ref = wav.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    x = (wav - mean) / std

    orig_tqdm = demucs.apply.tqdm
    demucs.apply.tqdm = _progress_patch(progress_cb, opts["shifts"])
    try:
        with torch.no_grad():
            sources = apply_model(model, x[None], device="cpu", split=True, progress=True, **opts)[0]
    finally:
        demucs.apply.tqdm = orig_tqdm
    sources = sources * std + mean

    named = dict(zip(model.sources, sources))
    named["other"] = named["other"] + named.pop("piano")

    out_dir.mkdir(parents=True, exist_ok=True)
    write_peaks({n: named[n] for n in STEMS}, out_dir / "peaks.json")
    with ThreadPoolExecutor(len(STEMS)) as ex:
        list(ex.map(lambda n: encode_mp3(named[n], out_dir / f"{n}.mp3"), STEMS))
    return STEMS
