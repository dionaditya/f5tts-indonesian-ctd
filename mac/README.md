# Running on a Mac (Apple Silicon, incl. M5)

```bash
bash setup_mac.sh                 # ~5 min, downloads 674 MB of weights + deps
./tts_mac.sh "Selamat pagi, ini suara model bahasa Indonesia." out/test.wav
```

`setup_mac.sh` creates `~/tts-indonesian/` with a private `.venv`, pulls the fp16
checkpoint, `vocab.txt`, `tts_run.py` and two reference clips from
<https://tts.qilion.web.id/models>, verifies the weight hash, and runs a load test.

Requirements: macOS 13+, Xcode command line tools, Python ≥ 3.10 arm64 (`brew install
python@3.12`). Everything stays inside the workdir.

## What the machine actually does

F5-TTS is a DiT/flow-matching model; on Apple Silicon it runs through PyTorch's MPS backend
(GPU) or CPU. `tts_mac.sh` tries `DEVICE=mps` first and retries on CPU if a kernel is
missing, printing which path it took. Force one explicitly:

```bash
DEVICE=cpu ./tts_mac.sh "Teks." out.wav
NFE=8   ./tts_mac.sh "Teks." out.wav      # faster, rougher
```

`tts_run.py` is mandatory rather than optional: it replaces `torchaudio.load` with a
soundfile implementation, because the torchcodec wheel that ships with `f5-tts` cannot
decode audio on these platforms (same failure we hit on the Linux GPU box:
`OSError: Could not load libtorchcodec_image.so`).

## Adding your own voice

A voice is just two files:

```
refs/suara-saya.wav   3–12 s, one speaker, no music/laughter, 16 kHz+
refs/suara-saya.txt   exactly what the clip says
```

```bash
./tts_mac.sh "Kalimat baru." out.wav suara-saya
# or point straight at a file (transcript taken from the sibling .txt):
./tts_mac.sh "Kalimat baru." out.wav /path/ke/klip.wav /path/ke/klip.txt
```

The same thing is available without any local setup at
<https://tts.qilion.web.id/generate> (upload a clip, or record from the microphone; the VPS
transcribes it and registers it as a voice).

## Honest expectations

- **Reference choice dominates.** Same weights, same sentence: 0.44 vs 0.81 whisper
  round-trip similarity depending only on which clip was used. Clean, single-speaker,
  accurately transcribed clips are the whole game.
- **This checkpoint is corpus-tinted.** It was finetuned on 17 podcast speakers, so a
  reference far outside that set drifts toward the podcast timbre.
- **Speed.** On this model, generation cost scales with output length and `nfe_step`, and
  it is ODE sampling — not a single forward pass. An 8-second sentence at `nfe 16` is
  seconds-to-tens-of-seconds on M-series GPU, versus ~150–250 s on the VPS CPU. I could not
  measure M5 timings myself (no macOS machine here), so treat those as expectations, not
  measurements; `tts_mac.sh` prints the device it used so the first run tells you.