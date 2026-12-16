#!/bin/bash
# run_v3.sh — v2 pipeline + PARALLEL whisper-medium transcription (4 shards).
# Shards transcribe only (--skip_dataset_write); a final single process builds the
# dataset from the per-episode sidecars (cheap, all cached). Then the same
# OOM-safe 5-epoch finetune with an auto-restart loop.
set -u
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }

export MALLOC_ARENA_MAX=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export HF_HUB_DISABLE_PROGRESS_BARS=1

LOG=/data/smoke_test/logs
CKPT_DIR=/opt/F5-TTS/ckpts/ctd_smoke
VOCAB=/opt/F5-TTS/data/Emilia_ZH_EN_pinyin/vocab.txt
OUT_DIR=/opt/F5-TTS/data/ctd_smoke_pinyin
SEG_DIR=/data/smoke_test/segments
EP_DIR=/data/smoke_test/episodes
FT_LOG=$LOG/finetune_v3.log
SHARDS=${SHARDS:-4}

mkdir -p "$LOG"
rm -f /tmp/v3_prep_done.txt /tmp/v3_train_ok.txt /tmp/v3_failed.txt

say "=== v3 START (pid $$) — parallel prep with $SHARDS shards ==="
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

( while true; do date +%s > /tmp/v3_hb.txt; sleep 20; done ) &
( while true; do
    echo "$(date '+%m-%d %H:%M:%S') mem_used_mb=$(free -m | awk '/Mem:/{print $3}') gpu_mb=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits) sidecars=$(ls $SEG_DIR/*.medium.jsonl 2>/dev/null | wc -l) updates=$(tail -c 400 $FT_LOG 2>/dev/null | tr '\r' '\n' | grep -o 'update=[0-9]*' | tail -1)"
    sleep 30
  done >> $LOG/mem_v3.log 2>&1 ) &

# num_workers 16 -> 4 (see run_v2.sh notes)
python3 - <<'PY'
p = "/opt/F5-TTS/src/f5_tts/train/finetune_cli.py"
s = open(p).read()
if "num_workers=4" not in s:
    s = s.replace("resumable_with_seed=666,", "num_workers=4, resumable_with_seed=666,")
    open(p, "w").write(s)
print("num_workers=4 applied" if "num_workers=4" in open(p).read() else "WARN num_workers patch did not apply")
PY

# --- STEP 1: parallel transcription (already-done episodes are skipped via sidecars) ---
say "=== STEP 1/5: parallel whisper-medium transcription ($SHARDS shards) ==="
prep_shard() {
  local i=$1
  for attempt in 1 2 3; do
    python3 /workspace/f5_bundle/prepare_ctd_f5.py \
      --episodes_dir "$EP_DIR" --segments_dir "$SEG_DIR" \
      --out_dir "$OUT_DIR" --pretrained_vocab "$VOCAB" \
      --whisper_model medium --max_episodes 0 \
      --shard_index "$i" --num_shards "$SHARDS" --skip_dataset_write \
      > "$LOG/prep_shard$i.log" 2>&1 && return 0
    say "shard $i attempt $attempt failed (see prep_shard$i.log); retry in $((attempt*30))s"
    sleep $((attempt * 30))
  done
  return 1
}

pids=()
for i in $(seq 0 $((SHARDS - 1))); do
  prep_shard "$i" &
  pids+=($!)
done
SHARD_FAIL=0
for p in "${pids[@]}"; do wait "$p" || SHARD_FAIL=1; done

if [ $SHARD_FAIL -eq 0 ]; then
  say "all shards finished; building dataset from sidecars"
  if python3 /workspace/f5_bundle/prepare_ctd_f5.py \
      --episodes_dir "$EP_DIR" --segments_dir "$SEG_DIR" \
      --out_dir "$OUT_DIR" --pretrained_vocab "$VOCAB" \
      --whisper_model medium --max_episodes 0 > "$LOG/prep_build.log" 2>&1; then
    touch /tmp/v3_prep_done.txt
    say "medium dataset ready"
    say "=== STEP 2/5: archive small-transcript checkpoints, train fresh ==="
    BACKUP=/opt/F5-TTS/ckpts/ctd_smoke_small_backup
    mkdir -p "$BACKUP"
    moved=0
    for f in "$CKPT_DIR"/model_*.pt; do
      [ -e "$f" ] && mv "$f" "$BACKUP/" && moved=$((moved + 1))
    done
    say "archived $moved checkpoint(s) to $BACKUP"
  else
    say "WARN: dataset build failed; falling back to existing dataset + resume"
    touch /tmp/v3_prep_failed.txt
  fi
else
  say "WARN: at least one shard failed; falling back to existing dataset + resume"
  touch /tmp/v3_prep_failed.txt
fi

# --- STEP 3: dataset self-test ---
say "=== STEP 3/5: dataset self-test ==="
if ! python3 - <<'PY'
import sys
sys.path.insert(0, "/opt/F5-TTS/src")
from f5_tts.model.dataset import load_dataset, collate_fn
from f5_tts.model.utils import get_tokenizer
ds = load_dataset("ctd_smoke", "pinyin", mel_spec_kwargs=dict(
    n_fft=1024, hop_length=256, win_length=1024, n_mel_channels=100,
    target_sample_rate=24000, mel_spec_type="vocos"))
print(f"dataset loaded: {len(ds)} samples")
item = ds[0]
print(f"__getitem__(0): mel {tuple(item['mel_spec'].shape)}, tokens {len(item['text'])}")
batch = collate_fn([ds[0], ds[1] if len(ds) > 1 else ds[0]])
print(f"collate OK: mel {tuple(batch['mel'].shape)}")
vm, vs = get_tokenizer("ctd_smoke", "pinyin")
print(f"tokenizer OK: vocab {vs}, space@{vm.get(' ')}")
assert item["mel_spec"].shape[0] == 100
print("DATASET SELF-TEST PASSED")
PY
then
  say "FATAL: dataset self-test failed"
  touch /tmp/v3_failed.txt
  exit 1
fi

# --- STEP 4: finetune with auto-restart ---
say "=== STEP 4/5: finetune (OOM-safe, auto-restart) ==="
cd /opt/F5-TTS || exit 1
FT_OK=0
for run in 1 2 3 4 5 6; do
  say "finetune invocation $run/6"
  python3 src/f5_tts/train/finetune_cli.py \
    --exp_name F5TTS_v1_Base \
    --dataset_name ctd_smoke \
    --tokenizer pinyin \
    --finetune \
    --learning_rate 1e-5 \
    --batch_size_per_gpu 2400 \
    --batch_size_type frame \
    --max_samples 32 \
    --grad_accumulation_steps 2 \
    --epochs 5 \
    --num_warmup_updates 200 \
    --save_per_updates 1200 \
    --last_per_updates 600 \
    --keep_last_n_checkpoints 2 \
    >> "$FT_LOG" 2>&1
  RC=$?
  say "finetune invocation $run exited rc=$RC"
  if [ $RC -eq 0 ]; then FT_OK=1; break; fi
  say "last log lines:"; tail -c 800 "$FT_LOG" | tr '\r' '\n' | tail -8
  say "mem at exit: $(free -m | awk '/Mem:/{print $3" MB used of "$2" MB"}')"
  [ $run -lt 6 ] && { say "restarting in 45s (resumes from model_last.pt)"; sleep 45; }
done

if [ $FT_OK -eq 1 ]; then
  say "=== finetune finished cleanly ==="
  mkdir -p /workspace/export
  cp -f "$CKPT_DIR"/model_last.pt /workspace/export/model_last.pt 2>/dev/null
  ls -la "$CKPT_DIR" | tail -8
  touch /tmp/v3_train_ok.txt
  rm -f /tmp/v3_failed.txt
else
  say "FATAL: finetune failed after 6 invocations"
  touch /tmp/v3_failed.txt
fi
say "=== v3 COMPLETE ==="