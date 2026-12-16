#!/bin/bash
# export_model.sh — slim the finetuned checkpoint down to inference weights (fp16
# safetensors), so the model survives container deletion and can be loaded with
# infer_cli -p <file>.safetensors
python3 - <<'PY'
import torch, os
from safetensors.torch import save_file

src = "/opt/F5-TTS/ckpts/ctd_smoke/model_last.pt"
out = "/workspace/export/F5TTS_ctd_15ep_fp16.safetensors"
ckpt = torch.load(src, map_location="cpu", weights_only=True)
sd = ckpt.get("ema_model_state_dict") or ckpt.get("model_state_dict")
print(f"loaded {src}: keys={list(ckpt.keys())}, tensors={len(sd)}")
for k in ["ema_model.mel_spec.mel_stft.mel_scale.fb", "ema_model.mel_spec.mel_stft.spectrogram.window"]:
    sd.pop(k, None)
sd16 = {k: v.to(torch.float16).contiguous() for k, v in sd.items()}
save_file(sd16, out)
print(f"wrote {out}: {os.path.getsize(out)/1e6:.1f} MB, {len(sd16)} tensors")
PY
ls -la /workspace/export/*.safetensors
sha256sum /workspace/export/F5TTS_ctd_15ep_fp16.safetensors
echo "=== EXPORT DONE ==="