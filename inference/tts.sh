#!/bin/bash
# tts.sh — one-shot Indonesian TTS with the finetuned model.
#
#   ./tts.sh "Teks yang mau diucapkan." [out.wav] [ref.wav] [ref.txt]
#
# Env:
#   DEVICE=cpu|cuda   (default cpu)          NFE=16|32|48   (default 32; 16 = ~2x faster)
#   CFG=2.0                                  PYVENV=/root/.venvs/tts
#
# Reference clip: 3–12 s of clean speech, same speaker you want cloned, plus its
# exact transcript. Defaults to the ref shipped with the model.
set -eu
MODEL_DIR=$(cd "$(dirname "$0")" && pwd)
PY=${PYVENV:-/root/.venvs/tts}/bin/python

TEXT=${1:?usage: tts.sh "text" [out.wav] [ref.wav] [ref.txt]}
OUT=${2:-$MODEL_DIR/out/tts_$(date +%s).wav}
REF=${3:-$MODEL_DIR/refs/ref_sample_2_casual.wav}
REFTXT=${4:-$MODEL_DIR/refs/ref_sample_2_casual.txt}
DEVICE=${DEVICE:-cpu}
NFE=${NFE:-32}
CFG=${CFG:-2.0}

mkdir -p "$(dirname "$OUT")"
cd "$MODEL_DIR"
"$PY" tts_run.py \
  -m F5TTS_v1_Base \
  -p "$MODEL_DIR/F5TTS_ctd_15ep_fp16.safetensors" \
  -v "$MODEL_DIR/vocab.txt" \
  -r "$REF" \
  -s "$(cat "$REFTXT")" \
  -t "$TEXT" \
  -o "$(dirname "$OUT")" \
  -w "$(basename "$OUT")" \
  --device "$DEVICE" \
  --nfe_step "$NFE" \
  --cfg_strength "$CFG" \
  --remove_silence
echo "wrote $OUT"