#!/bin/bash
# train_more.sh — continue the CTD finetune past the 5-epoch schedule.
# Resumes from ckpts/ctd_smoke/model_last.pt (Trainer computes start_epoch from the
# update count), same OOM-safe settings as run_v3.sh, auto-restart on crash/kill.
set -u
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }

export MALLOC_ARENA_MAX=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false

LOG=/data/smoke_test/logs
CKPT_DIR=/opt/F5-TTS/ckpts/ctd_smoke
FT_LOG=$LOG/finetune_more.log
TOTAL_EPOCHS=${TOTAL_EPOCHS:-15}

rm -f /tmp/more_ok.txt /tmp/more_failed.txt
say "=== train_more START — target $TOTAL_EPOCHS total epochs (resume from model_last.pt) ==="
cd /opt/F5-TTS || exit 1

OK=0
for run in 1 2 3 4 5 6; do
  say "invocation $run/6"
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
    --epochs "$TOTAL_EPOCHS" \
    --num_warmup_updates 200 \
    --save_per_updates 1200 \
    --last_per_updates 600 \
    --keep_last_n_checkpoints 2 \
    >> "$FT_LOG" 2>&1
  RC=$?
  say "invocation $run exited rc=$RC"
  if [ $RC -eq 0 ]; then OK=1; break; fi
  tail -c 600 "$FT_LOG" | tr '\r' '\n' | tail -6
  say "mem: $(free -m | awk '/Mem:/{print $3" MB / "$2" MB"}')"
  [ $run -lt 6 ] && { say "restart in 45s"; sleep 45; }
done

if [ $OK -eq 1 ]; then
  say "finetune (extended) finished cleanly"
  ls -la "$CKPT_DIR" | tail -5
  touch /tmp/more_ok.txt
else
  say "FATAL: extended finetune failed"
  touch /tmp/more_failed.txt
fi
say "=== train_more COMPLETE ==="