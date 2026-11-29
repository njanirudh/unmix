# mp3-stem: Specification

Nov 29, 2026 · @Anirudh

## Overview

StemSplit is a local web app that splits a song into five MP3 stems: vocals, guitar, bass, drums and other. It runs Demucs v4 `htdemucs_6s` on the CPU, and the README describes it as tuned for rock/metal. This spec describes the code in the `mp3-stem` repo at commit `ef70299`.

| Area | Supported | Not supported |
| --- | --- | --- |
| Input | Audio file upload, or a URL that yt-dlp can fetch, such as YouTube | Whole playlists |
| Processing | CPU, one job at a time | GPU, parallel jobs, cancelling a job |
| Access | Web UI and HTTP API on `localhost:8001` | Authentication, user accounts |
| Storage | Files in the local `./data` folder | Database, keeping queued jobs across restarts |

## Functional requirements

The app takes one audio source per job and produces five stems plus a zip.

### Inputs

| Input | Rule | If broken |
| --- | --- | --- |
| File extension | `.mp3`, `.wav`, `.flac`, `.m4a`, `.ogg`, `.opus` or `.aac` | Request rejected (400) |
| File content | ffmpeg can decode it | Job fails |
| URL | Starts with `http://` or `https://` | Request rejected (400) |
| URL duration | At most 15 minutes (`MAX_DURATION_MIN`) | Job fails |
| URL with a playlist | Only the single video is fetched | — |
| Preset | `fast` (default) or `quality` | Request rejected (400) |

If a request carries both a file and a URL, the file is used.

### Presets

| Preset | Shifted passes | Chunk overlap |
| --- | --- | --- |
| `fast` | 1 | 25% |
| `quality` | 3 | 50% |

The README gives about 2 minutes for a 4-minute song with Fast on a Core Ultra 7 265K. Both presets use random shifts, so repeat runs may not produce identical files.

### Outputs

- Five 44.1 kHz stereo MP3 stems at 320 kbps: `vocals`, `guitar`, `bass`, `drums`, `other`.
- The model's piano source is added into `other`.
- A stem peaking above 0.99 is scaled down to 0.99, independently of the other stems.
- `stems.zip` holds all five, uncompressed, in a folder named after the cleaned-up job title.
- The job title is the upload's file name without extension, or the video title for a URL.

### Retention

- Input files are deleted when their job ends, whether it succeeds or fails.
- Finished and failed jobs are restored after a restart.
- At startup, job folders older than `RETENTION_DAYS` (default 7) or without `meta.json` are deleted. `uploads/` is cleared.

### Web UI

- The user can drop or browse one or more audio files, or paste a URL and press Split.
- Fast or Quality is chosen before submitting; Fast is preselected.
- The job list refreshes every second. Running jobs show status and percent; ended jobs show preset and elapsed time.
- Each finished job has a player and download link per stem, and a zip download.
- Ended jobs can be removed. Failed jobs show the error message, and a rejected submission raises an alert.

## Architecture

StemSplit is a single container: a FastAPI app plus one background worker thread that uses all CPU cores.

&#91;embedded content: components and processing pipeline\]

Uploads skip the Download step. A failure at any step sets the job to `error` with a message. Decoding, separation and MP3 encoding are in `separate.py`.

## API

The HTTP API has no authentication; jobs are created with multipart form data and results are returned as JSON or files.

| Method and path | Request and response | Errors |
| --- | --- | --- |
| `POST /api/jobs` | `file` or `url`, optional `preset`; returns `{"job_id": "…"}` | 400: bad preset, file type or URL, or no input |
| `GET /api/jobs` | Up to 50 job objects, newest first | — |
| `GET /api/jobs/{id}` | One job object | 404 |
| `GET /api/jobs/{id}/stems/{name}.mp3` | One stem file | 404: no such job or stem |
| `GET /api/jobs/{id}/zip` | All stems as a zip | 404: no such job, or not done |
| `DELETE /api/jobs/{id}` | Removes the job and its outputs; returns `{"ok": true}` | 404; 409: job not finished |

These errors return `{"detail": "…"}`. FastAPI's generated `/docs` and `/openapi.json` are also served.

### Job object

| Field | Type | Meaning |
| --- | --- | --- |
| `id` | string | 12 hex characters |
| `title` | string | File name or video title; the URL until its download completes |
| `preset` | string | `fast` or `quality` |
| `source` | string | `upload` or `url` |
| `url` | string or null | Source URL |
| `status` | string | `queued`, `downloading`, `separating`, `encoding`, `done`, `error` |
| `progress` | number | 0 to 100 |
| `error` | string or null | Failure message |
| `stems` | string array | Stem names, once produced |
| `stem_urls` | object | Stem name to download path |
| `zip_url` | string or null | Set when `done` |
| `created` | number | Unix time in seconds |
| `elapsed` | number or null | Processing seconds, set when the job ends |

### Examples

```bash
curl -F file=@song.mp3 -F preset=fast localhost:8001/api/jobs
curl -F url=https://youtu.be/... localhost:8001/api/jobs
curl localhost:8001/api/jobs/<id>
curl -OJ localhost:8001/api/jobs/<id>/zip
```

## Setup and runtime

`docker compose up -d --build` starts the app at `http://localhost:8001`. The build bakes the model weights into the image, so separating uploaded files works offline.

| Setting | Default | Effect |
| --- | --- | --- |
| `RETENTION_DAYS` | 7 | Age limit used by the startup cleanup |
| `MAX_DURATION_MIN` | 15 | Longest URL source accepted, in minutes |
| `DATA_DIR` | `/data`, mounted from `./data` | Holds `uploads/` and `outputs/<job id>/` |

The first two are set in `docker-compose.yml`. The port binding is `127.0.0.1:8001` to container port 8000, with restart policy `unless-stopped`.

| Dependency | Version |
| --- | --- |
| Python | 3.11 (slim image) |
| torch, torchaudio | 2.1.2, CPU build |
| numpy | below 2 |
| demucs | 4.0.1 |
| fastapi | 0.115.6 |
| uvicorn | 0.34.0 |
| python-multipart | 0.0.20 |
| yt-dlp | Not pinned |
| ffmpeg | Not pinned (system package) |
| Deno, the JavaScript runtime yt-dlp uses for YouTube | Not pinned |

If YouTube downloads stop working, rebuild to get the latest yt-dlp: `docker compose build --no-cache && docker compose up -d`.

## Limitations and open questions

The two clearest gaps between the docs and the app are retention timing and Quality speed.

| Limitation | Detail |
| --- | --- |
| Retention runs only at startup | The README says stems are deleted after `RETENTION_DAYS`, but a running container keeps them until it restarts. |
| Quality is slower than stated | The UI and README say about 3×. The settings imply about 4.5× the model passes. Past local jobs on 428 s of audio took 97 s (Fast) and 736 s (Quality), or 7.6×; this is one uncontrolled pair. |
| Restart drops unfinished work | The queue is held in memory, and unfinished job folders are deleted at the next start. |
| Uploads are uncapped | Files have no size or duration limit, and the decoded track is held in memory. |
| Duration limit can be skipped | A URL source that reports no duration is not limited. |
| No login or origin check | Another web page open in your browser could likely submit jobs (not tested). |
| URLs are not filtered | Any `http(s)` address, including local network hosts, is passed to yt-dlp. |
| Stem balance can shift | Peak scaling is per stem, so loud stems may change level relative to the others. |
| No automated tests | The repo contains none. |

### Open questions

- [ ] Should cleanup run on a schedule, or should the README say it happens at startup?
- [ ] What speed should the Quality label state after a controlled benchmark?
- [ ] Should uploads have a size or duration limit?
- [ ] Will the app ever be reachable beyond localhost? That would need authentication and URL filtering.
