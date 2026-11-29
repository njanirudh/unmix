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

## Chords

Every finished job has a **Chords** tab next to the mixer. It shares the same Play button and seek bar, so you can switch tabs while the song plays.

- **Key and scale**, e.g. "E minor · Aeolian", with the scale notes (the current chord's notes light up), the pentatonic to solo over, and the tempo.
- **Now / Next**: the chord playing now, with a beat countdown to the next three.
- **Timeline**: bars and beats scroll under a fixed playhead. Chords are coloured by what they do in the key (home, away, tension, outside the key) and faded when the detector is less sure. Drag to scrub, click to jump, ctrl+scroll or pinch to zoom (4, 8 or 16 bars). The strip underneath shows the whole song.
- **Correct it**: double-click a chord, press **T** at the playhead, or use **Fix**. A corrected chord is pinned, and the rest of the song is re-read around it. Passages that sound the same take the same chord, and the correction also teaches it how that chord type sounds in this mix, so one Em helps every minor chord. A wrong correction spreads the same way, so remove it if things get worse.

It works from the separated stems with plain signal processing (librosa): the guitar gives the chord (the "other" stem takes over where the guitar rests), the bass helps pick the root, and the drums give the beat. It knows major, minor, power (5), maj7, m7, 7, sus2 and sus4 chords. Expect it to struggle with heavy distortion, power chords (there is no third to tell major from minor), and bleed from other instruments. 7th and sus chords are the least reliable. A downtuned guitar shows concert pitch (Eb instead of E).

The analysis runs after the stems are encoded, in a few seconds. Jobs from before this feature get it the first time their Chords tab opens.

### Chord benchmark

`bench/` renders synthetic songs with known chords as five stems and scores the analysis against them. Each scenario tests one weakness: clean, distorted chugs, bleed, Eb tuning, fast changes, a quiet-guitar section, verse/chorus form, and 7th/sus chords with inversions.

```bash
pip install librosa==0.10.2.post1 "numpy<2"          # or run inside the container with bench/ mounted
python -m bench.run                  # table of exact / root / majmin / segmentation / key / hint gain
python -m bench.run --save           # store as bench/baseline.json; later runs show the difference
python -m bench.sweep --cached TEMP=0.06,0.08 P_CHANGE=0.05,0.1   # grid-search settings in app/chords.py
```

Current baseline: 94.5% exact, 97.4% root on average. The synthetic songs are cleaner than real recordings, so keep settings that win here only if a real song doesn't get worse (for example, more flickering chords).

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
curl localhost:8001/api/jobs/<id>/chords                         # key, scale, beats, bars, chord segments
curl -X PUT -H 'content-type: application/json' \
  -d '[{"t": 12.0, "chord": "Em"}]' localhost:8001/api/jobs/<id>/chords/hints   # pin known chords, get the new result
curl -X POST localhost:8001/api/jobs/<id>/cancel
curl -X DELETE localhost:8001/api/jobs/<id>                      # remove a finished job
```

Accepted uploads: mp3, wav, flac, m4a, ogg, opus, aac. `preset` is `fast` (default) or `quality`.

A chord hint is `{"t": seconds, "chord": "Em"}`, plus an optional `"end"` to pin a whole stretch. Chords can be written `Em`, `E:min`, `F#m7`, `Bbmaj7`, `A5`, `Dsus4` or `N` (no chord). PUT replaces the whole list, so send `[]` to clear it.

## Project layout

```text
app/main.py           HTTP API and static files (FastAPI)
app/jobs.py           job queue, single worker thread, cancel, cleanup
app/separate.py       decode, Demucs separation, MP3 encoding, waveform data
app/chords.py         beat tracking, chroma, key, chord decoding with hints
bench/                synthetic chord benchmark and settings sweep
app/youtube.py        YouTube download via yt-dlp
app/static/index.html the whole UI (plain HTML, CSS and JS)
run.sh                start / stop / update helper
docs/                 specification, UI redesign notes, screenshots
```

Jobs run one at a time, and each uses every CPU core. The queue is held in memory, so jobs that haven't finished are lost when the container restarts.
