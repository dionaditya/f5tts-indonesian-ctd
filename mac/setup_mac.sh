#!/bin/bash
# setup_mac.sh — one-shot setup for running this Indonesian F5-TTS model on Apple Silicon
# (M-series, including M5). Installs a private venv, pulls the weights + vocab + reference
# clips from tts.qilion.web.id, and runs a load test.
#
#   bash setup_mac.sh [/path/to/workdir]
#
# Needs: macOS 13+, Xcode command line tools, Python >= 3.11 (brew install python@3.12).
# Everything installs into the workdir; nothing is written outside it.
set -euo pipefail

WORK="${1:-$HOME/tts-indonesian}"
BASE_URL="${BASE_URL:-https://tts.qilion.web.id/models}"
PY="${PYTHON:-python3}"

say() { printf '\n\033[1m%s\033[0m\n' "$*"; }

say "1/5 checking python"
if ! command -v "$PY" >/dev/null 2>&1; then
  echo "python3 not found. Install it first:  brew install python@3.12" >&2
  exit 1
fi
PYVER=$("$PY" -c 'import sys; print("%d%02d" % sys.version_info[:2])')
ARCH=$("$PY" -c 'import platform; print(platform.machine())')
echo "python $("$PY" -V 2>&1)  arch=$ARCH  workdir=$WORK"
if [ "$PYVER" -lt 310 ]; then
  echo "need Python >= 3.10 (f5-tts requirement); brew install python@3.12" >&2
  exit 1
fi
if [ "$ARCH" != "arm64" ]; then
  echo "warning: this is not an arm64 python — torch will be x86 and much slower." >&2
fi

mkdir -p "$WORK/refs" "$WORK/out"
cd "$WORK"

say "2/5 python environment"
if [ ! -d .venv ]; then
  "$PY" -m venv .venv
fi
# shellcheck disable=SC1091
. .venv/bin/activate
python -m pip install --quiet --upgrade pip
echo "installing torch + torchaudio (Apple Silicon wheels)…"
pip install --quiet torch torchaudio
echo "installing f5-tts + deps…"
pip install --quiet f5-tts soundfile faster-whisper

say "3/5 model files"
fetch() {  # url -> local path
  if [ -s "$2" ]; then
    echo "  have $2 ($(du -h "$2" | cut -f1))"
  else
    echo "  downloading $1"
    curl -fL --progress-bar -o "$2.part" "$1" && mv "$2.part" "$2"
  fi
}
fetch "$BASE_URL/F5TTS_ctd_15ep_fp16.safetensors" F5TTS_ctd_15ep_fp16.safetensors
fetch "$BASE_URL/vocab.txt" vocab.txt
fetch "$BASE_URL/tts_run.py" tts_run.py
for f in voice_a.wav voice_a.txt voice_b.wav voice_b.txt; do
  fetch "$BASE_URL/refs/$f" "refs/$f"
done

say "4/5 verifying the checkpoint hashes"
python - <<'PY'
import hashlib, pathlib
expect = "dbd46ec247eff0c77175062c43237e3037eac03fa1c1b4f676475f7e53696ec1"
h = hashlib.sha256()
with open("F5TTS_ctd_15ep_fp16.safetensors", "rb") as f:
    for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk)
got = h.hexdigest()
print("  sha256", got, "OK" if got == expect else "MISMATCH")
raise SystemExit(0 if got == expect else 1)
PY

say "5/5 load test (no generation yet)"
python tts_run.py --help > /dev/null
python - <<'PY'
import torch, platform
print("  torch", torch.__version__, "|", platform.machine())
print("  mps available:", torch.backends.mps.is_available())
print("  f5_tts import:", end=" ")
from f5_tts.infer.infer_cli import main  # noqa: F401
print("ok")
PY

cat <<EOF

$(printf '\033[1mready\033[0m') — generate speech with:

  cd $WORK
  ./tts_mac.sh "Selamat pagi, ini suara model bahasa Indonesia." out/test.wav

Voices live in $WORK/refs/ (voice_a, voice_b). Add your own by dropping
refs/<name>.wav (3–12 s, one speaker, clean) plus refs/<name>.txt (the exact words).

Notes for Apple Silicon:
  * tts_mac.sh tries the MPS (GPU) backend first and silently falls back to CPU if a
    kernel is missing — MPS support for this model is good but not guaranteed per OS version.
  * torchcodec on macOS cannot decode audio in some versions; tts_run.py already routes
    audio reads through soundfile instead, which is why you must use tts_run.py and not
    \`python -m f5_tts.infer.infer_cli\`.
EOF