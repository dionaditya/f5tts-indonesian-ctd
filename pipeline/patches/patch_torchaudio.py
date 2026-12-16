#!/usr/bin/env python3
"""
patch_torchaudio.py — make F5-TTS audio loading work on this container.

Problem: torchaudio 2.11 delegates decoding to torchcodec, but the installed
torchcodec 1.0.0 is a CUDA-13 build (wants libnvrtc.so.13 / libcudart.so.13)
while the container runs CUDA 12.6 -> torchaudio.load() raises OSError.
soundfile reads WAVs natively and works.

Fix: replace the torchaudio.load() call in CustomDataset.__getitem__ with a
soundfile read that produces the same (channels, samples) float tensor.
Patches whichever f5_tts is actually importable (editable repo OR site-packages).

Idempotent. Exit 0 on success, 1 if patch/self-test fails.
"""

import glob
import sys

import torch

# Locate the dataset.py of the f5_tts that is actually importable
import f5_tts
import os

candidates = []
for p in f5_tts.__path__:
    candidates.append(os.path.join(p, "model", "dataset.py"))
dataset_path = next((c for c in candidates if os.path.isfile(c)), None)
if dataset_path is None:
    print(f"FATAL: dataset.py not found in f5_tts paths: {list(f5_tts.__path__)}")
    sys.exit(1)
print(f"Patching: {dataset_path}")

src = open(dataset_path, encoding="utf-8").read()

MARKER = "# PATCHED: soundfile backend"
OLD = '            audio, source_sample_rate = torchaudio.load(row["audio_path"])'
NEW = (
    "            " + MARKER + " (torchcodec needs CUDA 13 libs; container has CUDA 12)\n"
    "            import soundfile as _sf\n"
    "            _audio_np, source_sample_rate = _sf.read(row[\"audio_path\"], dtype=\"float32\", always_2d=True)\n"
    "            audio = torch.from_numpy(_audio_np.T)  # (channels, samples), torchaudio.load-compatible"
)

if MARKER in src:
    print("Already patched — skipping")
elif OLD in src:
    src = src.replace(OLD, NEW)
    open(dataset_path, "w", encoding="utf-8").write(src)
    print("Patch applied")
else:
    print("FATAL: expected torchaudio.load line not found — dataset.py diverged")
    sys.exit(1)

# ---------------- self-tests ----------------
print("\n--- self-test 1: MelSpec (vocos) on random tensor ---")
from f5_tts.model.modules import MelSpec

ms = MelSpec(n_fft=1024, hop_length=256, win_length=1024, n_mel_channels=100,
             target_sample_rate=24000, mel_spec_type="vocos")
x = torch.randn(1, 24000)  # 1 s @ 24 kHz
out = ms(x)
assert out.ndim == 3 and out.shape[1] == 100, f"unexpected mel shape {tuple(out.shape)}"
print(f"OK: (1, 24000) -> mel {tuple(out.shape)}")

print("--- self-test 2: patched load path on a real episode WAV ---")
wavs = sorted(glob.glob("/data/smoke_test/episodes/*.wav"))
if not wavs:
    print("WARN: no episode WAVs to test with")
else:
    import soundfile as sf
    a, sr = sf.read(wavs[0], dtype="float32", always_2d=True)
    audio = torch.from_numpy(a.T)  # exactly what the patched __getitem__ does
    if audio.shape[0] > 1:
        audio = torch.mean(audio, dim=0, keepdim=True)
    mel = ms(audio).squeeze(0)
    print(f"OK: {os.path.basename(wavs[0])} ({audio.shape[1]/sr:.0f}s) -> mel {tuple(mel.shape)}")

print("--- self-test 3: convert_char_to_pinyin on Indonesian ---")
sys.path.insert(0, os.path.dirname(os.path.dirname(dataset_path)))
from f5_tts.model.utils import convert_char_to_pinyin
toks = convert_char_to_pinyin(["Halo, ini tested 123."], polyphone=True)[0]
assert isinstance(toks, list) and all(isinstance(t, str) for t in toks)
print(f"OK: {len(toks)} tokens, first 10: {toks[:10]}")

print("\nALL PATCH SELF-TESTS PASSED")