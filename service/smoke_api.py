#!/usr/bin/env python3
"""smoke_api.py — end-to-end check of the CPU TTS job API.

    python3 smoke_api.py "Teks uji." [voice] [nfe]

Submits a job, polls until it finishes, downloads the wav and verifies it is real audio.
Prints one line per state change so it is obvious when something stalls.
"""
import json
import sys
import time
import urllib.request

BASE = "https://tts.qilion.web.id"


def post(path, payload):
    req = urllib.request.Request(
        BASE + path, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def get(path, raw=False):
    with urllib.request.urlopen(BASE + path, timeout=120) as r:
        return r.read() if raw else json.load(r)


def main():
    text = sys.argv[1] if len(sys.argv) > 1 else "Halo, ini uji halaman generator suara."
    voice = sys.argv[2] if len(sys.argv) > 2 else "voice_a"
    nfe = int(sys.argv[3]) if len(sys.argv) > 3 else 16

    created = post("/api/jobs", {"text": text, "voice": voice, "nfe": nfe})
    jid = created["id"]
    print(f"job {jid} queued at position {created['position']}, eta ~{created['eta_seconds']}s")

    t0 = time.time()
    last = None
    while True:
        time.sleep(5)
        j = get(f"/api/jobs/{jid}")
        state = j["status"]
        if state != last:
            print(f"  [{int(time.time() - t0):3d}s] {state} "
                  f"{'position ' + str(j['position']) if state == 'queued' else 'elapsed ' + str(j.get('elapsed', '-'))}")
            last = state
        if state == "done":
            print(f"  done: {j['seconds_audio']}s audio in {j['elapsed']}s wall")
            break
        if state == "error":
            print("  ERROR:", j.get("error"))
            return 1
        if time.time() - t0 > 900:
            print("  TIMEOUT")
            return 1

    wav = get(f"/api/jobs/{jid}/audio", raw=True)
    ok = wav[:4] == b"RIFF" and wav[8:12] == b"WAVE"
    print(f"  wav {len(wav)} bytes, RIFF/WAVE header: {ok}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())