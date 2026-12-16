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

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse

MODEL_DIR = Path("/root/tts-model")
PY = "/root/.venvs/tts/bin/python"
CKPT = MODEL_DIR / "F5TTS_ctd_15ep_fp16.safetensors"
VOCAB = MODEL_DIR / "vocab.txt"
REFS = MODEL_DIR / "refs"
JOB_DIR = Path("/var/lib/tts/jobs")
JOB_DIR.mkdir(parents=True, exist_ok=True)
# user-supplied reference clips (voice cloning from your own audio)
UPLOAD_DIR = Path("/var/lib/tts/voices")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

MIN_REF_S, MAX_REF_S = 2.0, 15.0
MAX_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_UPLOADS = 40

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
    """Built-in references first, then anything uploaded to /var/lib/tts/voices."""
    seen: dict[str, str] = {}
    out: dict[str, dict] = {}
    for directory, builtin in ((REFS, True), (UPLOAD_DIR, False)):
        for wav in sorted(directory.glob("*.wav")):
            digest = hashlib.sha256(wav.read_bytes()).hexdigest()
            # dedupe built-ins only: a user who uploads a clip identical to a built-in
            # should still see their voice listed, not silently vanish
            if builtin and digest in seen:
                continue
            seen.setdefault(digest, wav.name)
            txt = wav.with_suffix(".txt")
            name = wav.stem.replace("ref_", "")
            if not builtin and name in out:
                name = f"{name}_up"
            out[name] = {
                "wav": str(wav),
                "txt": str(txt),
                "text": txt.read_text(encoding="utf-8").strip() if txt.exists() else "",
                "builtin": builtin,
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


_WHISPER = None


def _transcribe(path: Path) -> str:
    """Auto-transcript for an uploaded clip (whisper small, CPU int8). Best effort."""
    global _WHISPER
    import numpy as np
    import soundfile as sf
    from faster_whisper import WhisperModel

    if _WHISPER is None:
        _WHISPER = WhisperModel("small", device="cpu", compute_type="int8",
                                download_root="/var/lib/tts/whisper")
    audio, sr = sf.read(str(path), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if sr != 16000:  # linear resample is fine for ASR
        idx = np.linspace(0, len(audio) - 1, int(len(audio) * 16000 / sr))
        audio = np.interp(idx, np.arange(len(audio)), audio).astype("float32")
    segs, _ = _WHISPER.transcribe(audio, language="id", beam_size=5)
    return " ".join(s.text.strip() for s in segs).strip()


def _prepare_reference(src: Path, dst: Path) -> tuple[float, dict]:
    """Normalise an uploaded clip to the model's expected format: 24 kHz mono wav.

    Returns (duration_seconds, stats). Raises ValueError with a human-readable message
    when the clip cannot work as a reference.
    """
    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio

    try:
        data, sr = sf.read(str(src), dtype="float32", always_2d=True)
    except Exception as e:
        raise ValueError(f"cannot decode audio ({e.__class__.__name__}); send wav/mp3/flac/ogg/m4a")

    if data.size == 0:
        raise ValueError("audio file is empty")
    mono = data.mean(axis=1)
    dur = len(mono) / float(sr)
    if dur < MIN_REF_S:
        raise ValueError(f"reference is {dur:.1f}s; need at least {MIN_REF_S}s of speech")
    if dur > MAX_REF_S:
        mono = mono[: int(MAX_REF_S * sr)]
        dur = MAX_REF_S
    rms = float(np.sqrt((mono ** 2).mean()))
    peak = float(np.abs(mono).max())
    if rms < 0.004:
        raise ValueError(f"reference is nearly silent (rms {rms:.4f}); record louder")
    if sr != 24000:
        mono = torchaudio.functional.resample(
            torch.from_numpy(mono).unsqueeze(0), sr, 24000).squeeze(0).numpy()
    sf.write(str(dst), mono, 24000)
    return dur, {"rms": round(rms, 4), "peak": round(peak, 3), "source_sr": sr,
                 "clipped": peak > 0.995}


@app.post("/api/voices")
async def upload_voice(file: UploadFile = File(...), name: str = Form(""),
                       transcript: str = Form(""), auto_transcribe: bool = Form(True)):
    """Register a custom reference clip for zero-shot cloning.

    Send multipart/form-data with `file` (wav/mp3/flac/ogg/m4a, 2-15 s of one speaker) and
    optionally `transcript` + `name`. Without a transcript the clip is transcribed by
    whisper-small, which is convenient but MUST be checked by a human: a wrong transcript
    makes the clone pronounce the wrong sounds.
    """
    raw = await file.read()
    if not raw:
        raise HTTPException(400, "empty upload")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"file larger than {MAX_UPLOAD_BYTES // (1024*1024)} MB")

    safe = "".join(c for c in (name or file.filename or "voice").lower()
                   if c.isalnum() or c in "-_") or "voice"
    safe = safe[:32]
    tmp = UPLOAD_DIR / f".upload-{uuid.uuid4().hex}"
    tmp.write_bytes(raw)
    wav_out = UPLOAD_DIR / f"{safe}.wav"
    try:
        dur, stats = _prepare_reference(tmp, wav_out)
    except ValueError as e:
        tmp.unlink(missing_ok=True)
        raise HTTPException(400, str(e))
    finally:
        tmp.unlink(missing_ok=True)

    text = (transcript or "").strip()
    auto = False
    if not text and auto_transcribe:
        try:
            text = _transcribe(wav_out)
            auto = True
        except Exception as e:  # noqa: BLE001 — transcript is optional
            text = ""
            stats["asr_error"] = str(e)[:200]
    wav_out.with_suffix(".txt").write_text(text, encoding="utf-8")

    uploads = sorted(UPLOAD_DIR.glob("*.wav"), key=lambda p: p.stat().st_mtime)
    for stale in uploads[:-MAX_UPLOADS]:
        stale.unlink(missing_ok=True)
        stale.with_suffix(".txt").unlink(missing_ok=True)

    warn = None
    if not text:
        warn = "no transcript: the clone will be poor until you supply the words spoken"
    elif stats.get("clipped"):
        warn = "clip peaks at 0 dB; a cleaner recording clones better"
    return {"name": safe, "seconds": round(dur, 2), "transcript": text,
            "auto_transcribed": auto, **stats, "warning": warn}


@app.delete("/api/voices/{name}")
def delete_voice(name: str):
    wav = UPLOAD_DIR / f"{name}.wav"
    if not wav.exists():
        raise HTTPException(404, "no such uploaded voice (built-in voices cannot be deleted)")
    wav.unlink()
    wav.with_suffix(".txt").unlink(missing_ok=True)
    return {"deleted": name}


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