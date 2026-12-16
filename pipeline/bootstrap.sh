#!/bin/bash
# bootstrap.sh — one-shot: deps -> editable install -> dataset prep -> finetune.
# Runs fully detached (launched via launch.sh + nohup). Progress flags:
#   /tmp/bootstrap_started.txt  (set by launch.sh)
#   /tmp/prep_done.txt          (dataset prep finished)
#   /tmp/finetune_ok.txt        (training exited cleanly)
#   /tmp/finetune_failed.txt    (training crashed)
set -u
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }

# Retry wrapper: this container's network is flaky (SSL record errors, resets).
# Usage: retry "desc" pip install ...   (verifies via $1 command, up to 6 attempts)
retry_pip() {
  local desc="$1"; shift
  local import_check="$1"; shift
  for attempt in 1 2 3 4 5 6; do
    say "$desc (attempt $attempt/6)"
    if "$@" > /tmp/pip_out.txt 2>&1; then
      tail -3 /tmp/pip_out.txt
      if python3 -c "import $import_check" 2>/dev/null; then
        say "$desc OK"
        return 0
      fi
    fi
    tail -5 /tmp/pip_out.txt 2>/dev/null
    sleep $((attempt * 15))
  done
  say "FATAL: $desc failed after 6 attempts"
  return 1
}

say "=== STEP 1/5: dependencies ==="
if ! python3 -c "import torch" 2>/dev/null; then
  retry_pip "torch install" torch \
    pip install --retries 10 --timeout 60 torch torchaudio --index-url https://download.pytorch.org/whl/cu121 || exit 1
fi
python3 -c "import torch; print('torch', torch.__version__, '| cuda:', torch.cuda.is_available())"

if ! python3 -c "import faster_whisper" 2>/dev/null; then
  retry_pip "faster-whisper install" faster_whisper \
    pip install --retries 10 --timeout 60 faster-whisper || exit 1
fi
say "deps OK"

say "=== STEP 2/5: f5-tts editable install (so data/ + ckpts/ resolve to repo root) ==="
# Currently installed: f5-tts 1.2.0 from PyPI -> files('f5_tts') resolves to site-packages,
# making load_dataset() look in /opt/venv/lib/python3.12/data (nonexistent).
# Editable install from /opt/F5-TTS fixes resolution to /opt/F5-TTS/{data,ckpts}.
resolve_ok() {
  python3 - <<'PYEOF'
import os
from importlib.resources import files
try:
    p = files("f5_tts").joinpath("../../data")
    print("OK" if os.path.exists(p) and os.path.exists(p.joinpath("Emilia_ZH_EN_pinyin/vocab.txt")) else "BAD")
except Exception:
    print("BAD")
PYEOF
}
for attempt in 1 2 3 4 5 6; do
  say "f5-tts editable install (attempt $attempt/6)"
  pip install -e /opt/F5-TTS --no-deps --retries 10 --timeout 60 > /tmp/pip_out.txt 2>&1
  if [ "$(resolve_ok)" = "OK" ]; then
    say "f5_tts resolves to repo root: OK"
    break
  fi
  tail -5 /tmp/pip_out.txt 2>/dev/null
  sleep $((attempt * 15))
done
if [ "$(resolve_ok)" != "OK" ]; then
  say "editable install failed to resolve data dir — falling back to PyPI install + symlinks"
  pip install f5-tts==1.2.0 --no-deps --retries 10 --timeout 60 2>&1 | tail -2
  mkdir -p /opt/venv/lib/python3.12
  ln -sfn /opt/F5-TTS/data /opt/venv/lib/python3.12/data
  ln -sfn /opt/F5-TTS/ckpts /opt/venv/lib/python3.12/ckpts
  python3 -c "from importlib.resources import files; print('fallback resolve:', files('f5_tts').joinpath('../../data'))"
fi
# install the corrected config into the repo's configs dir (for the hydra/train.py path)
cp /workspace/f5_bundle/F5TTS_CTD_Smoke.yaml /opt/F5-TTS/src/f5_tts/configs/F5TTS_CTD_Smoke.yaml 2>/dev/null \
  && say "corrected hydra config copied to repo configs/" || say "WARN: could not copy hydra config (non-fatal)"

say "=== STEP 2b/5: patch torchaudio.load -> soundfile (torchcodec is CUDA-13, container is CUDA-12) ==="
python3 /workspace/f5_bundle/patch_torchaudio.py || { say "FATAL: torchaudio patch/self-test failed"; exit 1; }

say "=== STEP 3/5: verify pretrained vocab ==="
VOCAB=/opt/F5-TTS/data/Emilia_ZH_EN_pinyin/vocab.txt
test -f "$VOCAB" || { say "FATAL: $VOCAB missing"; exit 1; }
python3 - <<'PYEOF' || exit 1
with open("/opt/F5-TTS/data/Emilia_ZH_EN_pinyin/vocab.txt", "r", encoding="utf-8") as f:
    vm = {line[:-1]: i for i, line in enumerate(f)}
assert vm.get(" ") == 0, "space not at idx 0"
print(f"vocab OK: {len(vm)} tokens, space@0")
PYEOF

say "=== STEP 4a/5: validate prep on 1 episode (fail fast, ~5-15 min incl. model download) ==="
python3 /workspace/f5_bundle/prepare_ctd_f5.py \
  --episodes_dir /data/smoke_test/episodes \
  --segments_dir /data/smoke_test/segments \
  --out_dir /opt/F5-TTS/data/ctd_smoke_pinyin \
  --pretrained_vocab "$VOCAB" \
  --max_episodes 1
if [ $? -ne 0 ]; then say "FATAL: prep validation failed (1 episode)"; exit 1; fi
say "validation OK"

say "=== STEP 4b/5: full dataset prep (remaining episodes, expect 30-90 min) ==="
python3 /workspace/f5_bundle/prepare_ctd_f5.py \
  --episodes_dir /data/smoke_test/episodes \
  --segments_dir /data/smoke_test/segments \
  --out_dir /opt/F5-TTS/data/ctd_smoke_pinyin \
  --pretrained_vocab "$VOCAB" \
  --max_episodes 0
if [ $? -ne 0 ]; then say "FATAL: dataset prep failed"; exit 1; fi
touch /tmp/prep_done.txt
say "dataset prep complete"

say "=== STEP 4c/5: pre-download pretrained checkpoint (flaky-network protection) ==="
CKPT_OK=0
for attempt in 1 2 3 4 5; do
  python3 -c "from cached_path import cached_path; print('ckpt:', cached_path('hf://SWivid/F5-TTS/F5TTS_v1_Base/model_1250000.safetensors'))" \
    > /tmp/ckpt_dl.txt 2>&1 && { CKPT_OK=1; break; }
  tail -3 /tmp/ckpt_dl.txt 2>/dev/null
  say "checkpoint download attempt $attempt failed, retrying in $((attempt * 20))s"
  sleep $((attempt * 20))
done
[ $CKPT_OK -eq 1 ] && cat /tmp/ckpt_dl.txt || say "WARN: checkpoint pre-download failed; finetune will retry it itself"

say "=== STEP 4d/5: dataset load self-test (replicates training's first batch) ==="
python3 - <<'PYEOF' || { say "FATAL: dataset load self-test failed"; exit 1; }
import sys
sys.path.insert(0, "/opt/F5-TTS/src")
from f5_tts.model.dataset import load_dataset, collate_fn
from f5_tts.model.utils import get_tokenizer

ds = load_dataset("ctd_smoke", "pinyin", mel_spec_kwargs=dict(
    n_fft=1024, hop_length=256, win_length=1024, n_mel_channels=100,
    target_sample_rate=24000, mel_spec_type="vocos"))
print(f"dataset loaded: {len(ds)} samples")
item = ds[0]
print(f"__getitem__(0): mel {tuple(item['mel_spec'].shape)}, text tokens {len(item['text'])}")
batch = collate_fn([ds[0], ds[1] if len(ds) > 1 else ds[0]])
print(f"collate OK: mel {tuple(batch['mel'].shape)}, text_lengths {batch['text_lengths'].tolist()}")
vm, vs = get_tokenizer("ctd_smoke", "pinyin")
print(f"tokenizer OK: vocab {vs}, space@{vm.get(' ')}")
assert item["mel_spec"].shape[0] == 100
print("DATASET SELF-TEST PASSED")
PYEOF

say "=== STEP 5/5: finetune from pretrained F5TTS_v1_Base ==="
cd /opt/F5-TTS || exit 1
python3 src/f5_tts/train/finetune_cli.py \
  --exp_name F5TTS_v1_Base \
  --dataset_name ctd_smoke \
  --tokenizer pinyin \
  --finetune \
  --learning_rate 1e-5 \
  --batch_size_per_gpu 3200 \
  --batch_size_type frame \
  --max_samples 64 \
  --epochs 5 \
  --num_warmup_updates 200 \
  --save_per_updates 200 \
  --last_per_updates 100 \
  --keep_last_n_checkpoints 3 \
  > /data/smoke_test/logs/finetune.log 2>&1
FT_EXIT=$?
if [ $FT_EXIT -eq 0 ]; then
  say "finetune finished cleanly"
  touch /tmp/finetune_ok.txt
else
  say "finetune exited with code $FT_EXIT — see /data/smoke_test/logs/finetune.log"
  touch /tmp/finetune_failed.txt
fi
say "=== BOOTSTRAP COMPLETE ==="