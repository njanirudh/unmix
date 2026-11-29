# StemSplit

Local stem separator: **vocals · guitar · bass · drums · other**, tuned for rock/metal.
It uses Demucs v4 `htdemucs_6s` on the CPU, with piano folded into "other".

## Run
```bash
./run.sh          # build if needed, start, wait until it responds
./run.sh status   # is it up, and are jobs running?
./run.sh logs     # follow the logs
./run.sh stop
```
Open http://localhost:8001. Drag in an audio file or paste a YouTube link.

- **Fast**: about 2 min for a 4-min song on a Core Ultra 7 265K
- **Quality**: averages 3 shifted passes, so about 3× slower and slightly cleaner

Stems are saved as 320k MP3s in `./data/outputs/<job>/` and deleted after `RETENTION_DAYS` (default 7).

## API
```bash
curl -F file=@song.mp3 -F preset=fast localhost:8001/api/jobs      # -> {"job_id": ...}
curl -F url=https://youtu.be/... localhost:8001/api/jobs
curl localhost:8001/api/jobs/<id>                                   # status / progress
curl -OJ localhost:8001/api/jobs/<id>/zip
```

## YouTube stops working?
YouTube changes often. Rebuild to pick up the latest yt-dlp: `./run.sh update`
