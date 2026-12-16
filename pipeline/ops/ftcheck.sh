echo "=== dataset ==="; grep -E "Writing dataset|samples," /data/smoke_test/logs/prep_build.log | tail -2
echo "=== ckpts ==="; ls -la /opt/F5-TTS/ckpts/ctd_smoke/ | tail -4
echo "=== finetune_v3 progress ==="
tail -c 1500 /data/smoke_test/logs/finetune_v3.log | tr '\r' '\n' | grep -E "Epoch|it/s|update=" | tail -4
echo "=== memlog ==="; tail -3 /data/smoke_test/logs/mem_v3.log
echo "=== procs ==="; pgrep -af finetune_cli | head -2 | cut -c1-80
echo "hb=$(cat /tmp/v3_hb.txt) now=$(date +%s)"
