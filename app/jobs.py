"""In-memory job registry + single worker thread (each job uses all CPU cores)."""
import json
import os
import queue
import shutil
import threading
import time
import traceback
import uuid
import zipfile
from dataclasses import dataclass, field, asdict
from pathlib import Path

from . import separate, youtube

DATA = Path(os.getenv("DATA_DIR", "/data"))
UPLOADS = DATA / "uploads"
OUTPUTS = DATA / "outputs"
RETENTION_DAYS = float(os.getenv("RETENTION_DAYS", "7"))


@dataclass
class Job:
    id: str
    title: str
    preset: str
    source: str  # "upload" | "url"
    url: str | None = None
    input_path: str | None = None
    status: str = "queued"  # queued|downloading|separating|encoding|done|error
    progress: float = 0.0
    error: str | None = None
    stems: list[str] = field(default_factory=list)
    created: float = field(default_factory=time.time)
    elapsed: float | None = None

    def public(self):
        d = asdict(self)
        d.pop("input_path")
        d["stem_urls"] = {s: f"/api/jobs/{self.id}/stems/{s}.mp3" for s in self.stems}
        d["zip_url"] = f"/api/jobs/{self.id}/zip" if self.status == "done" else None
        return d


jobs: dict[str, Job] = {}
_q: "queue.Queue[str]" = queue.Queue()
_lock = threading.Lock()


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


def new_upload_path(filename: str) -> Path:
    UPLOADS.mkdir(parents=True, exist_ok=True)
    ext = Path(filename).suffix.lower() or ".mp3"
    return UPLOADS / f"{uuid.uuid4().hex}{ext}"


def _run(job: Job):
    t0 = time.time()
    out_dir = OUTPUTS / job.id
    try:
        if job.source == "url":
            job.status = "downloading"

            def dl_cb(p):
                job.progress = round(p * 10, 1)  # 0-10%

            path, title = youtube.download(job.url, UPLOADS / job.id, dl_cb)
            job.title = title
            job.input_path = str(path)

        job.status = "separating"
        job.progress = 10.0

        def sep_cb(p):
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
        job.status, job.progress = "done", 100.0
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        job.status, job.error = "error", (str(e) or e.__class__.__name__).removeprefix("ERROR: ")
    finally:
        job.elapsed = round(time.time() - t0, 1)
        _save_meta(job)
        # input no longer needed
        if job.input_path:
            Path(job.input_path).unlink(missing_ok=True)
        shutil.rmtree(UPLOADS / job.id, ignore_errors=True)


def _worker():
    separate.load_model()
    while True:
        job_id = _q.get()
        job = jobs.get(job_id)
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
