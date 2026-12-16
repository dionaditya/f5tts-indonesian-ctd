ls -la /tmp/ | grep v3_
echo "--- run_v3 tail ---"
tail -6 /data/smoke_test/logs/run_v3.log | tr '\r' '\n' | tail -5
echo "--- ckpts ---"
ls -la /opt/F5-TTS/ckpts/ctd_smoke/
echo "--- final loss ---"
grep -o "loss=[0-9.]*" /data/smoke_test/logs/finetune_v3.log | tail -5 | tr '\n' ' '
echo
