#!/usr/bin/env python3
"""Patch utils_infer.py: torchaudio.load -> soundfile (torchcodec in this image is a
CUDA-13 build and cannot load; container runs CUDA 12)."""
p = "/opt/F5-TTS/src/f5_tts/infer/utils_infer.py"
src = open(p).read()
old = "audio, sr = torchaudio.load(ref_audio)"
new = ("_sf_data, sr = __import__('soundfile').read(ref_audio, dtype='float32', always_2d=True)\n"
       "    audio = torch.from_numpy(_sf_data.T.copy())  # PATCHED: soundfile backend")
if "PATCHED: soundfile backend" in src:
    print("already patched")
elif old in src:
    src = src.replace(old, new)
    open(p, "w").write(src)
    print("patched utils_infer.py")
else:
    print("PATTERN NOT FOUND — inspect line 396 manually")