# CPU generation page + API

Live: <https://tts.qilion.web.id/generate> — type Indonesian text, pick a voice, get a WAV.
Everything runs on the VPS **CPU** (no GPU). A 4-second sentence takes ~3.5 minutes wall
clock, so the API is a job queue rather than a blocking call.

| file | what |
|---|---|
| `app.py` | FastAPI service: `POST /api/jobs`, `GET /api/jobs/{id}`, `GET /api/jobs/{id}/audio`, `GET /api/voices`, `GET /api/health` |
| `generate.html` | the page (static file, talks to `/api/*` via nginx) |
| `smoke_api.py` | end-to-end check: submit → poll → download → verify RIFF/WAVE |
| `tts-api.service` | systemd unit, `127.0.0.1:8810` |
| `nginx-location.conf` | `/api/` proxy with 1200 s read timeout + `/generate` shortcut |

## Turning any video/audio into a voice

`pick_ref_clip.py` finds a clean 5–10 s window in a long recording and writes the clip plus
its exact transcript:

```bash
python3 pick_ref_clip.py source.wav --out refs/name.wav --window 8 --model small --final-model medium
```

It transcribes with a cheap model, builds candidate windows **from whole whisper segments**
(not word timestamps — cutting at a word boundary clipped a syllable: "…ini" became
"Berini" in our own pick), ranks them by confidence and absence of silence, cuts with
padding, then re-transcribes only the chosen clip with a better model so the reference
transcript is exact. `run_yt_refs.sh` wraps yt-dlp + this + registration for YouTube links.
`verify_voices.py` then proves a voice actually clones: it generates a known sentence per
voice and scores the whisper round-trip (a valid WAV saying the wrong words is not success).

Watch the memory: whisper-medium needs ~4 GB, and running it inside a tool/session cgroup
gets OOM-killed — use `systemd-run --scope` for these jobs.

## Custom reference audio (voice cloning)

    POST /api/voices        multipart: file=<audio>, name=<slug>, transcript=<text>
                            -> {name, seconds, transcript, auto_transcribed, rms, peak,
                                source_sr, clipped, warning}
    DELETE /api/voices/{name}   remove an uploaded voice (built-ins are protected)

Accepts wav/mp3/m4a/flac/ogg up to 25 MB, 2–15 s of one speaker. The clip is decoded,
mixed to mono, resampled to 24 kHz, and rejected when it is silent (rms < 0.004), too short
(< 2 s) or undecodable. With no `transcript` supplied it is auto-transcribed by
whisper-small — useful, and dangerous if taken on trust: whisper turned "keluarga" into
"duarga" on our own clip, and a wrong transcript teaches the wrong pronunciation. The API
returns `auto_transcribed: true` and `clipped: true` so the UI can warn.

Uploaded voices live in `/var/lib/tts/voices/`, are listed alongside the built-ins (marked
`builtin: false`), and are pruned to the newest 40. The page exposes both a file picker and
a microphone recorder (`MediaRecorder`).

## Worker count: measured, not guessed

Same 3.5 s sentence at `--nfe_step 12` on this 16-core VPS, jobs pinned with `taskset`:

| workers × threads | wall clock per wave | throughput | latency per job |
|---|---|---|---|
| 1 × 16 | 1 job / 121 s | 1.00× | 121 s |
| 2 × 8 | 2 jobs / 193 s | 1.24× | 193 s |
| 4 × 4 | 4 jobs / 326 s | 1.48× | 324 s |

Parallelism buys little (1.5× at 4× the workers) because F5-TTS inference on CPU is
memory-bandwidth-bound, and latency degrades badly. The service therefore defaults to
**2 workers × 8 threads** — best throughput/latency compromise for a page a human waits
on. Override with `TTS_WORKERS` / `TTS_THREADS`.

Memory: each inference process is ~2.2 GB RSS. Four concurrent workers peaked at 13.2 GB of
23 GB on this box. Note that running the benchmark inside a *terminal-session cgroup* got
OOM-killed at that level (2.2 GB per process against a smaller cgroup limit); jobs run
under the systemd unit are unaffected.

## ETA honesty

`/api/jobs` returns `eta_seconds` computed from the last 6 jobs' real wall times, divided by
worker parallelism as `ceil(position / workers)` waves — not `position / workers`, because
the measured scaling is 1.24–1.48×, nowhere near linear. First job of the day returns a
35 s-per-audio-second default (~140 s for a 4 s sentence); measured reality is ~52 s per
audio second on this hardware.
