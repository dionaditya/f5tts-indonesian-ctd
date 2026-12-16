echo "sidecars: $(ls /data/smoke_test/segments/*.medium.jsonl 2>/dev/null | wc -l)/17"
echo "=== shard tails ==="
for i in 0 1 2 3; do
  echo "--- shard $i ---"
  tail -4 /data/smoke_test/logs/prep_shard$i.log 2>&1 | tr '\r' '\n' | tail -3
done
echo "=== v3 log ==="; tail -6 /data/smoke_test/logs/run_v3.log | tr '\r' '\n' | tail -4
echo "=== gpu/mem ==="; nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader; free -m | head -2 | tail -1
echo "hb=$(cat /tmp/v3_hb.txt) now=$(date +%s)"
echo "=== CHECK3 DONE ==="
