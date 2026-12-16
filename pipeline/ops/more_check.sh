tail -c 600 /data/smoke_test/logs/finetune_more.log | tr '\r' '\n' | grep -E "Epoch" | tail -2
tail -2 /data/smoke_test/logs/finetune_more.log | tr '\r' '\n' | tail -1
echo "flags: $(ls /tmp/ | grep -E 'more_|v3_' | tr '\n' ' ')"
echo "mem: $(free -m | awk '/Mem:/{print $3" MB / "$2" MB"}') gpu: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
echo "ckpts:"; ls /opt/F5-TTS/ckpts/ctd_smoke/ | tr '\n' ' '
