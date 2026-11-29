"""In-memory job registry + single worker thread (each job uses all CPU cores)."""
import json
import os
import queue
import re
import shutil
import threading
import time
import traceback
import uuid
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, asdict
from pathlib import Path

from . import chords, separate, youtube

DATA = Path(os.getenv("DATA_DIR", "/data"))
UPLOADS = DATA / "uploads"
OUTPUTS = DATA / "outputs"
RETENTION_DAYS = float(os.getenv("RETENTION_DAYS", "7"))
RUNNING = ("queued", "downloading", "separating", "encoding", "chords")


@dataclass
class Job:
    id: str
    title: str
    preset: str
    source: str  # "upload" | "url"
    url: str | None = None
    input_path: str | None = None
    status: str = "queued"  # queued|downloading|separating|encoding|chords|done|error
    progress: float = 0.0
    error: str | None = None
    stems: list[str] = field(default_factory=list)
    created: float = field(default_factory=time.time)
    started: float | None = None
    elapsed: float | None = None

    def public(self):
        d = asdict(self)
        d.pop("input_path")
        if self.started and self.elapsed is None:
            d["elapsed"] = round(time.time() - self.started, 1)
        done = self.status == "done"
        d["stem_urls"] = {s: f"/api/jobs/{self.id}/stems/{s}.mp3" for s in self.stems}
        d["zip_url"] = f"/api/jobs/{self.id}/zip" if done else None
        d["peaks_url"] = f"/api/jobs/{self.id}/peaks" if done else None
        d["chords_url"] = f"/api/jobs/{self.id}/chords" if done else None
        return d


class Cancelled(Exception):
    pass


jobs: dict[str, Job] = {}
_q: "queue.Queue[str]" = queue.Queue()
_lock = threading.Lock()
_cancel: set[str] = set()


def _save_meta(job: Job):
    d = OUTPUTS / job.id
    d.mkdir(parents=True, exist_ok=True)
    (d / "meta.json").write_text(json.dumps(asdict(job)))


def submit(title, preset, source, url=None, input_path=None) -> Job:
    job = Job(id=uuid.uuid4().hex[:12], title=title, preset=preset, source=source,
              url=url, input_path=str(input_path) if input_path else None)
    with _lock:
        jobs[job.id] = job
    _q.put(job.id)
    return job


def cancel(job: Job):
    """Queued jobs are dropped at once; a running job stops at its next progress update."""
    with _lock:
        if job.started is None:
            jobs.pop(job.id, None)
            if job.input_path:
                Path(job.input_path).unlink(missing_ok=True)
        else:
            _cancel.add(job.id)


def _check(job: Job):
    if job.id in _cancel:
        raise Cancelled()


def _message(e: Exception) -> str:
    """Short, readable error: drop yt-dlp's 'ERROR: [youtube] <id>: ' prefix."""
    msg = (str(e) or e.__class__.__name__).strip().removeprefix("ERROR: ")
    return re.sub(r"^\[[\w:]+\] [^\s:]+: ", "", msg)


def new_upload_path(filename: str) -> Path:
    UPLOADS.mkdir(parents=True, exist_ok=True)
    ext = Path(filename).suffix.lower() or ".mp3"
    return UPLOADS / f"{uuid.uuid4().hex}{ext}"


def peaks(job: Job) -> dict:
    """Waveform data; jobs made before it existed get it computed on first request."""
    path = OUTPUTS / job.id / "peaks.json"
    if not path.exists():
        with ThreadPoolExecutor(max(len(job.stems), 1)) as ex:
            wavs = ex.map(lambda s: separate.decode(OUTPUTS / job.id / f"{s}.mp3", sr=4000, channels=1), job.stems)
            separate.write_peaks(dict(zip(job.stems, wavs)), path)
    return json.loads(path.read_text())


def _run(job: Job):
    out_dir = OUTPUTS / job.id
    cancelled = False
    try:
        if job.source == "url":
            job.status = "downloading"

            def dl_cb(p):
                _check(job)
                job.progress = round(p * 10, 1)  # 0-10%

            path, title = youtube.download(job.url, UPLOADS / job.id, dl_cb)
            job.title = title
            job.input_path = str(path)
            _check(job)

        job.status = "separating"
        job.progress = 10.0

        def sep_cb(p):
            _check(job)
            job.progress = round(10 + p * 85, 1)  # 10-95%

        def enc_hook(p):
            sep_cb(p)
            if p >= 1.0:
                job.status = "encoding"

        job.stems = separate.separate(Path(job.input_path), out_dir, job.preset, enc_hook)
        with zipfile.ZipFile(out_dir / "stems.zip", "w", zipfile.ZIP_STORED) as z:
            safe = "".join(c for c in job.title if c.isalnum() or c in " -_").strip() or "stems"
            for s in job.stems:
                z.write(out_dir / f"{s}.mp3", f"{safe}/{s}.mp3")
        # Chord features now, so the Chords tab opens instantly. Never fails the job:
        # the tab retries lazily on first open.
        _check(job)
        job.status, job.progress = "chords", 97.0
        try:
            chords.features(out_dir)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
        _check(job)
        job.status, job.progress = "done", 100.0
    except Exception as e:  # noqa: BLE001
        if job.id in _cancel:
            cancelled = True
        else:
            traceback.print_exc()
            job.status, job.error = "error", _message(e)
    finally:
        _cancel.discard(job.id)
        if cancelled:
            shutil.rmtree(out_dir, ignore_errors=True)
            jobs.pop(job.id, None)
        else:
            job.elapsed = round(time.time() - job.started, 1)
            _save_meta(job)
        # input no longer needed
        if job.input_path:
            Path(job.input_path).unlink(missing_ok=True)
        shutil.rmtree(UPLOADS / job.id, ignore_errors=True)


def _worker():
    separate.load_model()
    while True:
        job_id = _q.get()
        with _lock:
            job = jobs.get(job_id)
            if job:
                job.started = time.time()
        if job:
            _run(job)


def _cleanup_and_restore():
    cutoff = time.time() - RETENTION_DAYS * 86400
    for d in OUTPUTS.glob("*"):
        meta = d / "meta.json"
        if not meta.exists() or d.stat().st_mtime < cutoff:
            shutil.rmtree(d, ignore_errors=True)
            continue
        try:
            job = Job(**json.loads(meta.read_text()))
            jobs[job.id] = job
        except Exception:  # noqa: BLE001
            pass
    shutil.rmtree(UPLOADS, ignore_errors=True)


def start():
    OUTPUTS.mkdir(parents=True, exist_ok=True)
    _cleanup_and_restore()
    UPLOADS.mkdir(parents=True, exist_ok=True)
    threading.Thread(target=_worker, daemon=True).start()
