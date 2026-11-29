#!/usr/bin/env bash
# StemSplit helper.
#   ./run.sh            build (if needed) and start, then print the URL
#   ./run.sh stop       stop the container
#   ./run.sh restart    restart without rebuilding
#   ./run.sh update     rebuild from scratch to get the latest yt-dlp (fixes YouTube breakage)
#   ./run.sh logs       follow the logs
#   ./run.sh status     container state and running jobs
set -euo pipefail
cd "$(dirname "$0")"

URL="${STEMSPLIT_URL:-http://localhost:8001}"

die() { echo "error: $*" >&2; exit 1; }
command -v docker >/dev/null || die "docker is not installed"
docker compose version >/dev/null 2>&1 || die "docker compose is not available"

running_jobs() {
  local body
  body=$(curl -sf "$URL/api/jobs" 2>/dev/null) || { echo 0; return; }
  { grep -oE '"status":"(queued|downloading|separating|encoding|chords)"' <<<"$body" || true; } | wc -l | tr -d ' '
}

# Stopping or rebuilding drops queued and running jobs, so check first.
confirm_if_busy() {
  local n
  n=$(running_jobs)
  [ "$n" -eq 0 ] && return 0
  echo "$n job(s) still queued or running; they will be lost."
  [ -t 0 ] || die "not interactive; wait for them to finish or cancel them first"
  read -r -p "Continue anyway? [y/N] " ans
  [[ "$ans" =~ ^[Yy]$ ]] || { echo "Aborted."; exit 1; }
}

wait_ready() {
  printf "Waiting for StemSplit"
  for _ in $(seq 1 60); do
    if curl -sf "$URL/api/info" >/dev/null 2>&1; then
      printf "\nStemSplit is running at %s\n" "$URL"
      return 0
    fi
    printf "."
    sleep 1
  done
  printf "\n"
  die "not responding after 60 s; see ./run.sh logs"
}

case "${1:-start}" in
  start|up)
    confirm_if_busy
    docker compose up -d --build
    wait_ready
    ;;
  stop|down)
    confirm_if_busy
    docker compose down
    ;;
  restart)
    confirm_if_busy
    docker compose restart
    wait_ready
    ;;
  update)
    confirm_if_busy
    docker compose build --no-cache
    docker compose up -d
    wait_ready
    ;;
  logs)
    docker compose logs -f
    ;;
  status)
    docker compose ps
    if curl -sf "$URL/api/info" >/dev/null 2>&1; then
      echo "Responding at $URL, $(running_jobs) job(s) queued or running"
    else
      echo "Not responding at $URL"
    fi
    ;;
  -h|--help|help)
    sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'
    ;;
  *)
    die "unknown command '$1' (try ./run.sh help)"
    ;;
esac
