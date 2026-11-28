"""YouTube (or any yt-dlp supported site) -> mp3."""
import os
from pathlib import Path

import yt_dlp

MAX_DURATION = int(os.getenv("MAX_DURATION_MIN", "15")) * 60


def download(url: str, out_dir: Path, progress_cb=lambda p: None) -> tuple[Path, str]:
    out_dir.mkdir(parents=True, exist_ok=True)

    def hook(d):
        if d.get("status") == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate")
            if total:
                progress_cb(d.get("downloaded_bytes", 0) / total)

    def length_filter(info, *, incomplete):
        dur = info.get("duration")
        if dur and dur > MAX_DURATION:
            return f"Video is {dur // 60} min; limit is {MAX_DURATION // 60} min"
        return None

    opts = {
        "format": "bestaudio/best",
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "outtmpl": str(out_dir / "source.%(ext)s"),
        "match_filter": length_filter,
        "progress_hooks": [hook],
        "postprocessors": [
            {"key": "FFmpegExtractAudio", "preferredcodec": "mp3", "preferredquality": "320"}
        ],
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
    if info is None:
        raise ValueError("Could not fetch video")
    path = out_dir / "source.mp3"
    if not path.exists():
        dur = info.get("duration") or 0
        if dur > MAX_DURATION:
            raise ValueError(f"Video is {dur // 60} min; limit is {MAX_DURATION // 60} min")
        raise ValueError("Download failed (no audio produced)")
    return path, info.get("title") or "YouTube audio"
