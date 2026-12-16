# Running inference

Two supported shapes: **batch/CLI on CPU** (this box, no GPU) and **CLI on a GPU box**
(SaladCloud). Both use the same command; only `--device` and the wall-clock change.

Everything below was executed; the numbers are measured, not estimated.

## 0. What you need

| file | where |
|---|---|
| `F5TTS_ctd_15ep_fp16.safetensors` | [release v1.0](https://github.com/dionaditya/f5tts-indonesian-ctd/releases/tag/v1.0) — 674 MB, sha256 `dbd46ec2…96ec1` |
| `vocab.txt` | this directory (2,545 tokens, space at index 0 — must be this exact file) |
| a reference clip + its transcript | `refs/ref_*.wav` + `.txt` here, or 3–12 s of any clean speech |

`tts_run.py` is a thin wrapper around `f5_tts.infer.infer_cli` that replaces
`torchaudio.load` with a soundfile implementation. **This is required** — the torchcodec
wheel that ships with f5-tts cannot load its shared library
(`OSError: Could not load .../libtorchcodec_image.so`) and every reference-audio read goes
through `torchaudio.load`. Without the wrapper, inference dies before the model loads.

## 1. CPU (this host) — verified 2026-12-16

```bash
# one-time env (torch is CPU-only, 2.3 GB with deps)
python3.13 -m venv /root/.venvs/tts
/root/.venvs/tts/bin/pip install torch==2.9.1 torchaudio==2.9.1 \
    --index-url https://download.pytorch.org/whl/cpu
/root/.venvs/tts/bin/pip install f5-tts faster-whisper

# generate
./tts.sh "Selamat pagi, ini uji coba model bahasa Indonesia." out/pagi.wav
```

Measured on this 16-core Xeon (no GPU), 4.45 s of output:

| nfe_step | wall clock | realtime factor |
|---|---|---|
| 16 | 141 s | ~32× slower than realtime |
| 32 (default quality) | ~280 s | ~63× slower |

ASR round-trip on that file: 0.87 similarity — the fp16 release weights load and speak
correctly. **CPU is fine for batch jobs (files, nightly renders), not for an interactive
API** — one sentence costs minutes.

## 2. GPU (SaladCloud) — the same command, ~15× faster

The container group `tts-gpu` (RTX 4090) is currently **stopped**. To use it:

```bash
set -a; source /root/.config/saladcloud/salad.env; set +a
saladcloud cg start tts-gpu --wait          # or cg create … --gpu "RTX 4090 (24 GB)"
saladcloud cg instances list -c tts-gpu --output json | grep -E 'ssh_ip|ssh_port'

# inside the box, F5-TTS + patches are already installed at /opt/F5-TTS
cd /opt/F5-TTS
python3 -m f5_tts.infer.infer_cli -m F5TTS_v1_Base \
  -p /workspace/export/F5TTS_ctd_15ep_fp16.safetensors \
  -v /opt/F5-TTS/data/Emilia_ZH_EN_pinyin/vocab.txt \
  -r ref.wav -s "reference transcript" \
  -t "Teks Indonesia." -o /workspace/out -w out.wav --device cuda --nfe_step 48
```

Measured there: ~9 s wall clock per 8 s sentence at nfe 48 (RTX 4090, ~11 GB VRAM).
Remember `saladcloud cg stop tts-gpu` afterwards — it bills while running.

## 3. HTTP API (if you want a service, not a CLI)

`f5-tts` already installs FastAPI + uvicorn. A minimal shim, queue-friendly because CPU
inference takes minutes:

```python
# serve.py — POST /tts {"text": "...", "ref": "refs/ref_x.wav"} -> audio/wav
import subprocess, tempfile, pathlib, json
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response

app = FastAPI()
ROOT = pathlib.Path("/root/tts-model")

@app.post("/tts")
def tts(payload: dict):
    text = (payload.get("text") or "").strip()
    if not 3 <= len(text) <= 400:
        raise HTTPException(400, "text must be 3..400 chars")
    out = ROOT / "out" / f"api_{next(tempfile._get_candidate_names())}.wav"
    ref = payload.get("ref") or str(ROOT / "refs/ref_sample_2_casual.wav")
    r = subprocess.run([str(ROOT / "tts.sh"), text, str(out), ref,
                        ref.replace(".wav", ".txt")], capture_output=True, text=True)
    if r.returncode != 0 or not out.exists():
        raise HTTPException(500, r.stderr[-500:])
    data = out.read_bytes()
    out.unlink(missing_ok=True)
    return Response(data, media_type="audio/wav")

@app.get("/healthz")
def health():
    return {"ok": True, "model": "F5TTS_ctd_15ep_fp16"}
```

```bash
/root/.venvs/tts/bin/uvicorn serve:app --host 127.0.0.1 --port 8810 --timeout-keep-alive 300
```

Put it behind nginx with a long `proxy_read_timeout` (≥600 s on CPU) — see the vhost in
`ops/nginx-tts.qilion.web.id.conf` for the pattern.

For interactive latency, run this shim on the GPU box instead of the VPS
(`--device cuda`), and keep the VPS for static samples.

## Changing the speaker

There is **no speaker ID or embedding in F5-TTS** — the voice *is* the reference clip. The
model reads `ref.wav` + its exact transcript and continues in that timbre, so switching
speaker is switching those two arguments:

```bash
./tts.sh "Teks baru." out.wav refs/budi.wav refs/budi.txt     # voice = refs/budi
./tts.sh "Teks baru." out2.wav refs/sari.wav refs/sari.txt    # voice = refs/sari
```

A voice preset is therefore just two files next to each other:

```
refs/<voice>.wav   3–12 s of that speaker, single voice, no music/laughter/overlap
refs/<voice>.txt   exactly what the clip says (punctuation optional, words must match)
```

Recording a new reference from your own audio:

```bash
# 1. cut 8-10 s of clean speech (ffmpeg -ss/-t on the source, or any editor)
ffmpeg -ss 00:03:12 -t 9 -i source.mp3 -ar 24000 -ac 1 refs/sari.wav
# 2. transcribe it, then CORRECT the text by hand — a wrong transcript is worse than none
/root/.venvs/tts/bin/python - <<'PY'
from faster_whisper import WhisperModel
import soundfile as sf, torch, torchaudio
a, sr = sf.read("refs/sari.wav", dtype="float32")
a16 = torchaudio.functional.resample(torch.from_numpy(a).unsqueeze(0), sr, 16000).squeeze(0).numpy()
segs, _ = WhisperModel("small", device="cpu", compute_type="int8").transcribe(a16, language="id", beam_size=5)
print(" ".join(s.text.strip() for s in segs))
PY
```

Two things to expect from this checkpoint:

- **The corpus leaks into the clone.** The finetune saw ~17 podcast speakers, so a
  reference very unlike that set (much higher pitch, very different accent) comes out
  halfway toward the podcast timbre. Female refs pull toward the corpus's female voices;
  a clean broadcast-style male ref works best.
- **Reference quality ≫ parameter tuning.** Same checkpoint, same sentence, refs chosen
  automatically: 0.44 vs 0.81 ASR similarity (`pipeline/infer_best.sh`). If a voice
  sounds wrong, change the ref before touching `--nfe_step`/`--cfg_strength`.

For a fixed set of production voices, keep one `refs/<name>.{wav,txt}` per voice, and have
the service accept a voice name instead of a path (`voices/` dict in the shim). A voice
you need to sound *native* — not corpus-tinted — needs its own finetune on that speaker's
data, not a better reference.