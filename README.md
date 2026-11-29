# unmix

Split a song into **vocals, guitar, bass, drums and other**, on your own machine, then play the stems back together with mute and solo.
The app shows up as **StemSplit** in the browser.

It runs [Demucs v4](https://github.com/facebookresearch/demucs) (`htdemucs_6s`) on the CPU in a Docker container.
Demucs' piano stem is folded into "other". Inputs are audio files or YouTube links.

![StemSplit: one song running, one finished with the guitar soloed](docs/screenshots/desktop.png)

## Features

- **Synced multitrack player.** One Play button and seek bar drive all five stems. Mute (M) or solo (S) any stem: solo the guitar to learn a part, or mute it to play along.
- **Waveforms per stem**, filled in as the song plays. Click one to jump there.
- **Downloads**: each stem as a 320 kbps MP3, or all of them in one zip.
- **YouTube links** via [yt-dlp](https://github.com/yt-dlp/yt-dlp), up to 15 minutes long.
- **Job queue** with stage, percentage and elapsed time. Jobs can be cancelled.
- **Responsive layout**: in a narrow window the controls stack (right screenshot below).

<p>
  <img src="docs/screenshots/player.png" alt="Player with the guitar soloed, waveforms filled up to the play position" width="68%">
  <img src="docs/screenshots/phone.png" alt="The same player at phone width" width="28%">
</p>

## Run

Needs Docker with Compose. The first build downloads PyTorch and the model weights (the image is about 1.7 GB); after that it works offline for uploaded files.

```bash
./run.sh          # build if needed, start, wait until it responds
./run.sh status   # is it up, and are jobs running?
./run.sh logs     # follow the logs
./run.sh restart  # restart without rebuilding
./run.sh stop
```

Then open <http://localhost:8001>. It listens on localhost only, and there are no accounts or passwords, so don't expose the port to a network.

`stop`, `restart` and `update` ask before going ahead if a job is still queued or running, because those jobs are lost.

## Fast or Quality

| Preset | What it does | 7-minute song on a Core Ultra 7 265K |
| --- | --- | --- |
| Fast | One pass, 25% overlap between chunks | 1m 37s |
| Quality | Three shifted passes averaged, 50% overlap | 12m 16s |

Fast takes about 2 minutes for a typical 4-minute song. Quality is a little cleaner but much slower than the "~3×" the UI suggests; those two runs were 7.6× apart.

## Files and settings

Each job gets a folder in `./data/outputs/<job id>/` with the five MP3s, `stems.zip`, waveform data and `meta.json`. Uploaded and downloaded source audio is deleted once the job ends.

| Setting (in `docker-compose.yml`) | Default | Effect |
| --- | --- | --- |
| `RETENTION_DAYS` | 7 | Job folders older than this are deleted the next time the app starts |
| `MAX_DURATION_MIN` | 15 | Longest YouTube video accepted, in minutes |

Old jobs are only cleaned up at startup, so a container that runs for weeks keeps them until it restarts.

## YouTube stops working?

YouTube changes often. Rebuild from scratch to pick up the latest yt-dlp:

```bash
./run.sh update
```

## API

Everything the page does goes through a small JSON API (interactive docs at <http://localhost:8001/docs>):

```bash
curl -F file=@song.mp3 -F preset=fast localhost:8001/api/jobs   # -> {"job_id": "..."}
curl -F url=https://youtu.be/... localhost:8001/api/jobs
curl localhost:8001/api/jobs/<id>                                # status, progress, stem URLs
curl -OJ localhost:8001/api/jobs/<id>/zip                        # all stems
curl -OJ localhost:8001/api/jobs/<id>/stems/guitar.mp3           # one stem
curl -X POST localhost:8001/api/jobs/<id>/cancel
curl -X DELETE localhost:8001/api/jobs/<id>                      # remove a finished job
```

Accepted uploads: mp3, wav, flac, m4a, ogg, opus, aac. `preset` is `fast` (default) or `quality`.

## Project layout

```text
app/main.py           HTTP API and static files (FastAPI)
app/jobs.py           job queue, single worker thread, cancel, cleanup
app/separate.py       decode, Demucs separation, MP3 encoding, waveform data
app/youtube.py        YouTube download via yt-dlp
app/static/index.html the whole UI (plain HTML, CSS and JS)
run.sh                start / stop / update helper
docs/                 specification, UI redesign notes, screenshots
```

Jobs run one at a time, and each uses every CPU core. The queue is held in memory, so jobs that haven't finished are lost when the container restarts.
