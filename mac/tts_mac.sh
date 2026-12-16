#!/bin/bash
# tts_mac.sh — generate Indonesian speech on Apple Silicon with the finetuned checkpoint.
#
#   ./tts_mac.sh "Teks yang mau diucapkan." [out.wav] [voice] [ref.txt]
#
#   voice: a name in refs/ (voice_a, voice_b, or your own refs/<name>.wav),
#          or a path to a wav:  ./tts_mac.sh "Halo." out.wav refs/my-voice.wav
#
# Env: DEVICE=mps|cpu (default mps, auto-falls back to cpu), NFE=16 (8..32),
#      CFG=2.0, TTS_HOME=~/tts-indonesian
set -u

WORK="${TTS_HOME:-$HOME/tts-indonesian}"
CKPT="$WORK/F5TTS_ctd_15ep_fp16.safetensors"
VOCAB="$WORK/vocab.txt"
RUNNER="$WORK/tts_run.py"
DEVICE="${DEVICE:-mps}"
NFE="${NFE:-16}"
CFG="${CFG:-2.0}"

TEXT="${1:-}"
OUT="${2:-$WORK/out/tts_$(date +%s).wav}"
VOICE="${3:-voice_a}"
REFTXT="${4:-}"

usage() {
  sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'
  exit 1
}
[ -n "$TEXT" ] || usage
[ -f "$CKPT" ] || { echo "missing $CKPT — run setup_mac.sh first" >&2; exit 1; }
[ -f "$RUNNER" ] || { echo "missing $RUNNER — run setup_mac.sh first" >&2; exit 1; }

# resolve the reference clip
case "$VOICE" in
  */*|*.wav)
    REF="$VOICE" ;;
  *)
    REF="$WORK/refs/$VOICE.wav" ;;
esac
[ -f "$REF" ] || { echo "no such reference: $REF" >&2; ls "$WORK/refs" >&2; exit 1; }

if [ -z "$REFTXT" ]; then
  if [ -f "${REF%.wav}.txt" ]; then
    REFTXT="${REF%.wav}.txt"
  else
    echo "no transcript for $REF — pass ref.txt as the 4th argument (it must be the exact words spoken)" >&2
    exit 1
  fi
fi

mkdir -p "$(dirname "$OUT")"

gen() {  # $1 = device
  PYTORCH_ENABLE_MPS_FALLBACK=1 "$WORK/.venv/bin/python" "$RUNNER" \
    -m F5TTS_v1_Base \
    -p "$CKPT" -v "$VOCAB" \
    -r "$REF" -s "$(cat "$REFTXT")" -t "$TEXT" \
    -o "$(dirname "$OUT")" -w "$(basename "$OUT")" \
    --device "$1" --nfe_step "$NFE" --cfg_strength "$CFG" --remove_silence
}

echo "device=$DEVICE nfe=$NFE voice=$(basename "$REF") → $OUT"
if gen "$DEVICE"; then
  :
elif [ "$DEVICE" = "mps" ]; then
  echo "MPS run failed — retrying on CPU (slower but reliable)" >&2
  gen cpu || { echo "generation failed on CPU too" >&2; exit 1; }
fi

[ -f "$OUT" ] || { echo "no output produced" >&2; exit 1; }
"$WORK/.venv/bin/python" - "$OUT" <<'PY'
import sys, soundfile as sf
info = sf.info(sys.argv[1])
print(f"wrote {sys.argv[1]}: {info.duration:.2f}s @ {info.samplerate} Hz")
PY