#!/usr/bin/env python3
"""verify_voices.py — generate one sentence per registered voice and score it.

    python3 verify_voices.py cerita_pendek narator_dua [--nfe 8]

For each voice: submit a job, wait, download the wav, transcribe it back with whisper and
report similarity to the requested sentence. This is the only check that proves a reference
clip actually clones (a valid wav that says the wrong words still passes a RIFF test).
"""
from __future__ import annotations

import argparse
import difflib
import io
import json
import re
import sys
import time
import urllib.request

BASE = "http://127.0.0.1:8810"
SENTENCE = "Ini contoh suara dari klip referensi yang baru saya unggah, semoga terdengar jelas."


def post(path, payload):
    req = urllib.request.Request(BASE + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def get(path, raw=False):
    with urllib.request.urlopen(BASE + path, timeout=300) as r:
        return r.read() if raw else json.load(r)


def asr(wav_bytes: bytes) -> str:
    import numpy as np
    import soundfile as sf
    import torch
    import torchaudio
    from faster_whisper import WhisperModel

    data, sr = sf.read(io.BytesIO(wav_bytes), dtype="float32", always_2d=True)
    mono = data.mean(axis=1)
    if sr != 16000:
        mono = torchaudio.functional.resample(torch.from_numpy(mono).unsqueeze(0), sr, 16000
                                              ).squeeze(0).numpy()
    model = WhisperModel("small", device="cpu", compute_type="int8")
    segs, _ = model.transcribe(mono, language="id", beam_size=5)
    return " ".join(s.text.strip() for s in segs)


def norm(s):
    return re.sub(r"[^a-z ]", "", s.lower()).split()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("voices", nargs="+")
    ap.add_argument("--nfe", type=int, default=8)
    ap.add_argument("--sentence", default=SENTENCE)
    args = ap.parse_args()

    for voice in args.voices:
        t0 = time.time()
        try:
            created = post("/api/jobs", {"text": args.sentence, "voice": voice, "nfe": args.nfe})
        except Exception as e:
            print(f"{voice}: submit failed — {e}")
            continue
        jid = created["id"]
        status = "queued"
        while True:
            time.sleep(5)
            j = get(f"/api/jobs/{jid}")
            status = j["status"]
            if status in ("done", "error"):
                break
            if time.time() - t0 > 900:
                status = "timeout"
                break
        if status != "done":
            print(f"{voice}: {status} — {j.get('error')}")
            continue
        wav = get(f"/api/jobs/{jid}/audio", raw=True)
        heard = asr(wav)
        sim = difflib.SequenceMatcher(None, norm(args.sentence), norm(heard)).ratio()
        print(f"{voice}: {j['seconds_audio']}s audio in {j['elapsed']}s · "
              f"sim={sim:.3f} · heard: {heard[:110]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())