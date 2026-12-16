#!/usr/bin/env python3
"""app.py — CPU TTS service for the finetuned Indonesian F5-TTS model.

CPU inference is slow (~35 s of wall clock per second of audio per worker), so the API is a
job queue with several parallel workers:

    POST /api/jobs            {"text": "...", "voice": "voice_a", "nfe": 16}
                              -> {"id": "...", "position": 1, "eta_seconds": 90}
    GET  /api/jobs/{id}       -> {"status": "queued|running|done|error", ...}
    GET  /api/jobs/{id}/audio -> audio/wav  (only when status == done)
    GET  /api/voices          -> reference clips available
    GET  /api/health          -> worker/queue state

Worker count and threads per worker come from the env: TTS_WORKERS (default 4) and
TTS_THREADS (default cores // workers). Each worker is pinned to its own core slice with
taskset, because a single F5-TTS CPU generation does not scale linearly with threads —
more workers with fewer threads each raise throughput (bench_cpu_workers.sh measured it).
"""
from __future__ import annotations

import hashlib
import os
import queue
import shutil
import subprocess
import threading
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse

MODEL_DIR = Path("/root/tts-model")
PY = "/root/.venvs/tts/bin/python"
CKPT = MODEL_DIR / "F5TTS_ctd_15ep_fp16.safetensors"
VOCAB = MODEL_DIR / "vocab.txt"
REFS = MODEL_DIR / "refs"
JOB_DIR = Path("/var/lib/tts/jobs")
JOB_DIR.mkdir(parents=True, exist_ok=True)

MAX_TEXT = 400
ALLOWED_NFE = {8, 12, 16, 24, 32}
GEN_TIMEOUT = 1200
KEEP_JOBS = 60

CORES = os.cpu_count() or 4
NUM_WORKERS = max(1, int(os.environ.get("TTS_WORKERS", "2")))
THREADS_PER = max(1, int(os.environ.get("TTS_THREADS", str(CORES // NUM_WORKERS))))
TASKSET = shutil.which("taskset")

app = FastAPI(title="Indonesian TTS (CPU)")
Q: "queue.Queue[str]" = queue.Queue()
JOBS: dict[str, dict] = {}
LOCK = threading.Lock()
RECENT: list[tuple[float, float]] = []  # (audio_seconds, wall_seconds)


def voice_catalog() -> dict[str, dict]:
    seen: dict[str, str] = {}
    out: dict[str, dict] = {}
    for wav in sorted(REFS.glob("*.wav")):
        digest = hashlib.sha256(wav.read_bytes()).hexdigest()
        if digest in seen:
            continue
        seen[digest] = wav.name
        txt = wav.with_suffix(".txt")
        name = wav.stem.replace("ref_", "")
        out[name] = {
            "wav": str(wav),
            "txt": str(txt),
            "text": txt.read_text(encoding="utf-8").strip() if txt.exists() else "",
        }
    return out


def secs_per_audio_second() -> float:
    if not RECENT:
        return 35.0
    audio = sum(a for a, _ in RECENT[-8:])
    wall = sum(w for _, w in RECENT[-8:])
    return max(5.0, wall / audio) if audio else 35.0


def estimate(position: int, audio_guess: float = 4.0) -> int:
    """Queue wait + this job's own generation.

    Parallel workers only buy ~1.5x throughput on this box (measured: 1x16 threads 121 s,
    2x8 threads 193 s, 4x4 threads 324 s for the same 3.5 s sentence), so a queued job waits
    roughly ceil(position / workers) full job durations — not position / workers of one.
    """
    if RECENT:
        per_job = sum(w for _, w in RECENT[-6:]) / len(RECENT[-6:])
    else:
        per_job = secs_per_audio_second() * audio_guess
    waves = max(1, -(-max(1, position) // NUM_WORKERS))  # ceil division
    return int(20 + waves * per_job)


@app.get("/api/health")
def health():
    return {"ok": True, "model": CKPT.name, "device": "cpu",
            "workers": NUM_WORKERS, "threads_per_worker": THREADS_PER,
            "cores": CORES, "queued": Q.qsize(),
            "recent_jobs": len(RECENT),
            "secs_per_audio_second": round(secs_per_audio_second(), 1)}


@app.get("/api/voices")
def voices():
    return [{"name": k, "transcript": v["text"][:160]}
            for k, v in voice_catalog().items()]


@app.post("/api/jobs")
async def create_job(request: Request):
    try:
        payload = await request.json()
    except Exception:
        raise HTTPException(400, "body must be JSON")
    text = (payload.get("text") or "").strip()
    voice = (payload.get("voice") or next(iter(voice_catalog()))).strip()
    try:
        nfe = int(payload.get("nfe") or 16)
    except (TypeError, ValueError):
        raise HTTPException(400, "nfe must be an integer")

    if not 3 <= len(text) <= MAX_TEXT:
        raise HTTPException(400, f"text must be 3..{MAX_TEXT} characters")
    if nfe not in ALLOWED_NFE:
        raise HTTPException(400, f"nfe must be one of {sorted(ALLOWED_NFE)}")
    catalog = voice_catalog()
    if voice not in catalog:
        raise HTTPException(400, f"unknown voice {voice!r}; have {sorted(catalog)}")

    jid = uuid.uuid4().hex[:12]
    with LOCK:
        while len(JOBS) >= KEEP_JOBS:
            oldest = min(JOBS, key=lambda k: JOBS[k]["created"])
            old = JOBS.pop(oldest)
            (JOB_DIR / f"{oldest}.wav").unlink(missing_ok=True)
            del old
        JOBS[jid] = {
            "id": jid, "status": "queued", "created": time.time(),
            "text": text, "voice": voice, "nfe": nfe,
            "position": Q.qsize() + 1, "started": None, "finished": None,
            "seconds_audio": None, "error": None,
        }
    Q.put(jid)
    return {"id": jid, "position": Q.qsize(), "eta_seconds": estimate(Q.qsize())}


@app.get("/api/jobs/{jid}")
def job_status(jid: str):
    job = JOBS.get(jid)
    if not job:
        raise HTTPException(404, "unknown job")
    data = {k: job[k] for k in ("id", "status", "nfe", "voice", "text", "error", "seconds_audio")}
    data["position"] = job["position"] if job["status"] == "queued" else 0
    data["workers"] = NUM_WORKERS
    if job["started"]:
        end = job["finished"] or time.time()
        data["elapsed"] = round(end - job["started"], 1)
    if job["status"] == "done":
        data["audio_url"] = f"/api/jobs/{jid}/audio"
    return data


@app.get("/api/jobs/{jid}/audio")
def job_audio(jid: str):
    job = JOBS.get(jid)
    if not job:
        raise HTTPException(404, "unknown job")
    if job["status"] != "done":
        raise HTTPException(409, f"job is {job['status']}")
    wav = JOB_DIR / f"{jid}.wav"
    if not wav.exists():
        raise HTTPException(410, "audio expired")
    return FileResponse(wav, media_type="audio/wav", filename=f"tts_{jid}.wav")


def worker(slot: int):
    lo = slot * THREADS_PER
    hi = lo + THREADS_PER - 1
    while True:
        jid = Q.get()
        job = JOBS.get(jid)
        if not job:
            continue
        job.update(status="running", started=time.time(), position=0)
        with LOCK:
            waiting = [j for j in JOBS.values() if j["status"] == "queued"]
            for pos, j in enumerate(sorted(waiting, key=lambda x: x["created"]), start=1):
                j["position"] = pos
        v = voice_catalog()[job["voice"]]
        out = JOB_DIR / f"{jid}.wav"
        env = {**os.environ,
               "OMP_NUM_THREADS": str(THREADS_PER), "MKL_NUM_THREADS": str(THREADS_PER),
               "TOKENIZERS_PARALLELISM": "false"}
        cmd = [PY, str(MODEL_DIR / "tts_run.py"),
               "-m", "F5TTS_v1_Base", "-p", str(CKPT), "-v", str(VOCAB),
               "-r", v["wav"], "-s", v["text"], "-t", job["text"],
               "-o", str(JOB_DIR), "-w", f"{jid}.wav",
               "--device", "cpu", "--nfe_step", str(job["nfe"]),
               "--cfg_strength", "2.0", "--remove_silence"]
        if TASKSET:
            cmd = [TASKSET, "-c", f"{lo}-{hi}"] + cmd
        log = JOB_DIR / f"{jid}.log"
        try:
            with open(log, "w") as lf:
                rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT,
                                    timeout=GEN_TIMEOUT, env=env,
                                    cwd=str(MODEL_DIR)).returncode
            if rc != 0 or not out.exists():
                tail = log.read_text(errors="replace")[-400:] if log.exists() else ""
                raise RuntimeError(f"generation failed rc={rc}: {tail}")
            import soundfile as sf
            audio_s = sf.info(str(out)).duration
            wall = time.time() - job["started"]
            with LOCK:
                RECENT.append((audio_s, wall))
                del RECENT[:-20]
            job.update(status="done", finished=time.time(), seconds_audio=round(audio_s, 2))
        except Exception as e:  # noqa: BLE001 — surfaced to the client
            job.update(status="error", finished=time.time(), error=str(e)[:400])
        finally:
            log.unlink(missing_ok=True)


for _slot in range(NUM_WORKERS):
    threading.Thread(target=worker, args=(_slot,), daemon=True).start()