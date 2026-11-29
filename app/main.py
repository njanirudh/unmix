import shutil
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from . import chords, jobs, youtube
from .separate import PRESETS, STEMS

ALLOWED_EXT = {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".opus", ".aac"}
STATIC = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(_):
    jobs.start()
    yield


app = FastAPI(title="StemSplit", lifespan=lifespan)


@app.get("/api/info")
def info():
    return {
        "model": "htdemucs_6s",
        "device": "cpu",
        "retention_days": jobs.RETENTION_DAYS,
        "max_duration_min": youtube.MAX_DURATION // 60,
        "formats": sorted(ALLOWED_EXT),
        "passes": {name: p["shifts"] for name, p in PRESETS.items()},
    }


@app.post("/api/jobs")
async def create_job(
    file: UploadFile | None = File(None),
    url: str | None = Form(None),
    preset: str = Form("fast"),
):
    if preset not in PRESETS:
        raise HTTPException(400, f"preset must be one of {list(PRESETS)}")
    if file and file.filename:
        ext = Path(file.filename).suffix.lower()
        if ext not in ALLOWED_EXT:
            raise HTTPException(400, f"Unsupported file type '{ext}'. Use: {', '.join(sorted(ALLOWED_EXT))}")
        dest = jobs.new_upload_path(file.filename)
        with dest.open("wb") as f:
            shutil.copyfileobj(file.file, f)
        job = jobs.submit(Path(file.filename).stem, preset, "upload", input_path=dest)
    elif url and url.strip():
        url = url.strip()
        if not url.startswith(("http://", "https://")):
            raise HTTPException(400, "URL must start with http:// or https://")
        job = jobs.submit(url, preset, "url", url=url)
    else:
        raise HTTPException(400, "Provide an audio file or a URL")
    return {"job_id": job.id}


@app.get("/api/jobs")
def list_jobs():
    return sorted((j.public() for j in jobs.jobs.values()), key=lambda j: -j["created"])[:50]


def _job(job_id: str):
    job = jobs.jobs.get(job_id)
    if not job:
        raise HTTPException(404, "Job not found")
    return job


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    return _job(job_id).public()


@app.get("/api/jobs/{job_id}/stems/{name}.mp3")
def get_stem(job_id: str, name: str):
    job = _job(job_id)
    if name not in STEMS or name not in job.stems:
        raise HTTPException(404, "Stem not found")
    return FileResponse(jobs.OUTPUTS / job.id / f"{name}.mp3", media_type="audio/mpeg",
                        filename=f"{job.title} - {name}.mp3")


@app.get("/api/jobs/{job_id}/zip")
def get_zip(job_id: str):
    job = _job(job_id)
    path = jobs.OUTPUTS / job.id / "stems.zip"
    if job.status != "done" or not path.exists():
        raise HTTPException(404, "Not ready")
    return FileResponse(path, media_type="application/zip", filename=f"{job.title} - stems.zip")


@app.get("/api/jobs/{job_id}/peaks")
def get_peaks(job_id: str):
    job = _job(job_id)
    if job.status != "done":
        raise HTTPException(404, "Not ready")
    return jobs.peaks(job)


def _chords_dir(job_id: str) -> Path:
    job = _job(job_id)
    if job.status != "done":
        raise HTTPException(404, "Not ready")
    d = jobs.OUTPUTS / job.id
    if not all((d / f"{s}.mp3").exists() for s in ("guitar", "bass", "drums")):
        raise HTTPException(404, "This job has no guitar, bass and drums stems")
    return d


@app.get("/api/jobs/{job_id}/chords")
def get_chords(job_id: str):
    """Key, scale and chord timeline. Jobs made before this feature get their features computed now (~10 s)."""
    return chords.analyse(_chords_dir(job_id))


@app.put("/api/jobs/{job_id}/chords/hints")
def put_hints(job_id: str, hints: list[dict] = Body(...)):
    """Replace the known chords: [{"t": seconds, "chord": "Em", "end": optional seconds}]."""
    d = _chords_dir(job_id)
    if len(hints) > 500:
        raise HTTPException(400, "Too many hints")
    try:
        chords.save_hints(d, hints)
    except (KeyError, TypeError, ValueError) as e:
        raise HTTPException(400, f"Bad hint: {e}") from None
    return chords.analyse(d)


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str):
    job = _job(job_id)
    if job.status not in jobs.RUNNING:
        raise HTTPException(409, "Job already finished")
    jobs.cancel(job)
    return {"ok": True}


@app.delete("/api/jobs/{job_id}")
def delete_job(job_id: str):
    job = _job(job_id)
    if job.status not in ("done", "error"):
        raise HTTPException(409, "Job still running")
    shutil.rmtree(jobs.OUTPUTS / job.id, ignore_errors=True)
    jobs.jobs.pop(job.id, None)
    return {"ok": True}


app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
