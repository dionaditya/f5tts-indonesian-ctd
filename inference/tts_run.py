#!/usr/bin/env python
"""tts_run.py — F5-TTS inference entry point with the torchcodec workaround.

The torchcodec wheel bundled with f5-tts cannot load its shared library on this
image (`OSError: Could not load .../libtorchcodec_image.so`), which breaks
`torchaudio.load()` — used to read the reference clip. We replace torchaudio.load
with a soundfile-backed equivalent before f5_tts imports it, then hand off to the
stock infer_cli (same flags as `python -m f5_tts.infer.infer_cli`).

    python tts_run.py -m F5TTS_v1_Base -p model.safetensors -v vocab.txt \
        -r ref.wav -s "ref transcript" -t "Teks Indonesia." -o out -w out.wav \
        --device cpu
"""
import sys

import numpy as np
import soundfile as sf
import torch
import torchaudio


def _soundfile_load(path, **kwargs):
    data, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return torch.from_numpy(data.T.copy()), sr


def _soundfile_save(path, tensor, sample_rate, **kwargs):
    arr = tensor.detach().cpu().numpy()
    sf.write(str(path), arr.T if arr.ndim > 1 else arr, int(sample_rate))


torchaudio.load = _soundfile_load
torchaudio.save = _soundfile_save

from f5_tts.infer.infer_cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())