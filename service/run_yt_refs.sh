#!/bin/bash
# run_yt_refs.sh — pick + register the YouTube reference clips, run OUTSIDE the tool
# session's memory cgroup (whisper medium needs >4 GB, which that cgroup kills).
set -u
YT=/root/tts-model/yt
PICK=/root/tts-service/pick_ref_clip.py
PY=/root/.venvs/tts/bin/python
API=http://127.0.0.1:8810
LOG=$YT/make_refs.log
: > "$LOG"

say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

pick() {  # $1=source  $2=out  $3=target seconds
  say "picking from $(basename "$1") (target ${3}s)"
  systemd-run --scope --unit="pick-$(basename "${2%.wav}")" --quiet \
    env OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 "$PY" "$PICK" "$1" \
      --out "$2" --window "$3" --model small --final-model medium 2>&1 | tee -a "$LOG"
  say "exit=$? -> $2"
}

pick "$YT/dCHxriGMCNM.wav" "$YT/ref_cerita_pendek.wav" 8
pick "$YT/excerpt2.wav" "$YT/ref_narator_dua.wav" 8

register() {  # $1=wav  $2=name
  local wav=$1 name=$2
  if [ ! -s "$wav" ]; then say "missing $wav — not registering $name"; return 1; fi
  say "registering $name"
  curl -sS -X POST "$API/api/voices" \
    -F "file=@$wav" -F "name=$name" \
    -F "transcript=$(cat "${wav%.wav}.txt")" | tee -a "$LOG"
  echo | tee -a "$LOG"
}

register "$YT/ref_cerita_pendek.wav" cerita_pendek
register "$YT/ref_narator_dua.wav" narator_dua

say "voices now: $(curl -sS "$API/api/voices")"
say "DONE"