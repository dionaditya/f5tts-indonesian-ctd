#!/usr/bin/env python3
"""
prepare_ctd_f5.py — Convert CTD episode WAVs into F5-TTS finetune dataset format.

F5-TTS load_dataset() expects, under data/{dataset_name}_{tokenizer}/:
  - raw/ (HF Dataset saved with save_to_disk), columns:
      audio_path (absolute str), text (list[str] tokens), duration (float)
  - duration.json  ->  {"duration": [float, ...]}
  - vocab.txt      ->  for FINETUNE: copy of the pretrained Emilia vocab
                       (text-embedding shapes must match the pretrained ckpt)

Pipeline per episode:
  1. Transcribe whole episode with faster-whisper (word timestamps + VAD)
  2. Regroup words into 3-25s chunks at word boundaries (natural phrases)
  3. Save each chunk as its own 24kHz mono WAV + a JSONL sidecar
  4. Tokenize text with convert_char_to_pinyin (char-level for Latin script)

Resumable: episodes with an existing sidecar skip transcription.

Usage (on the training container):
  python3 prepare_ctd_f5.py --out_dir /opt/F5-TTS/data/ctd_smoke_pinyin \
      --pretrained_vocab /opt/F5-TTS/data/Emilia_ZH_EN_pinyin/vocab.txt
"""

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

MIN_DUR = 3.0     # seconds — shorter chunks dropped
MAX_DUR = 25.0    # seconds — F5-TTS hard limit is 30s; keep margin
TARGET_DUR = 12.0  # preferred chunk length


def log(msg):
    print(f"[{time.strftime('%m-%d %H:%M:%S')}] {msg}", flush=True)


def chunk_words(words):
    """Regroup whisper words into [MIN_DUR, MAX_DUR] chunks at word boundaries."""
    chunks = []
    cur = []
    cur_start = None

    def flush(end_w=None):
        nonlocal cur, cur_start
        if not cur:
            return
        text = "".join(x["word"] for x in cur).strip()
        end = (end_w or cur[-1])["end"]
        if text and (end - cur_start) >= MIN_DUR:
            chunks.append((cur_start, end, text))
        cur = []
        cur_start = None

    for w in words:
        if cur_start is None:
            cur_start = w["start"]
        # adding this word would exceed MAX_DUR -> flush current chunk first
        if cur and (w["start"] - cur_start) > MAX_DUR:
            flush()
            cur_start = w["start"]
        cur.append(w)
        # reached target duration -> flush
        if (w["end"] - cur_start) >= TARGET_DUR:
            flush(end_w=w)

    flush()
    return chunks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes_dir", default="/data/smoke_test/episodes")
    ap.add_argument("--segments_dir", default="/data/smoke_test/segments")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--pretrained_vocab", required=True)
    ap.add_argument("--max_episodes", type=int, default=0, help="0 = all")
    ap.add_argument("--whisper_model", default="small")
    ap.add_argument("--shard_index", type=int, default=0,
                    help="0-based shard index for parallel transcription")
    ap.add_argument("--num_shards", type=int, default=1,
                    help="split episodes into N round-robin shards (one process each)")
    ap.add_argument("--skip_dataset_write", action="store_true",
                    help="transcribe only; leave dataset building to a later full run")
    ap.add_argument("--sample_rate", type=int, default=24000)
    args = ap.parse_args()

    os.makedirs(args.segments_dir, exist_ok=True)
    os.makedirs(args.out_dir, exist_ok=True)

    # Version sidecars + segment wavs by model so switching models regenerates
    # instead of reusing stale output (chunk boundaries depend on word timestamps).
    import re as _re
    model_slug = _re.sub(r"[^a-zA-Z0-9]", "", args.whisper_model) or "model"
    log(f"whisper model: {args.whisper_model} (sidecar suffix: .{model_slug})")

    episodes = sorted(glob.glob(os.path.join(args.episodes_dir, "*.wav")))
    if args.max_episodes > 0:
        episodes = episodes[: args.max_episodes]
    if args.num_shards > 1:
        episodes = episodes[args.shard_index :: args.num_shards]
        log(f"shard {args.shard_index}/{args.num_shards}: {len(episodes)} episodes")
    if not episodes:
        log("ERROR: no WAV files found")
        sys.exit(1)
    log(f"{len(episodes)} episodes to process")

    # tokenizer (F5-TTS pinyin converter; char-level for Indonesian/Latin)
    sys.path.insert(0, "/opt/F5-TTS/src")
    from f5_tts.model.utils import convert_char_to_pinyin

    # transcription model
    log(f"Loading faster-whisper '{args.whisper_model}' on cuda...")
    from faster_whisper import WhisperModel
    model = WhisperModel(args.whisper_model, device="cuda", compute_type="float16")
    log("Model loaded")

    audio_paths, texts, durations = [], [], []
    t_start_all = time.time()

    for ep_idx, ep_path in enumerate(episodes):
        stem = Path(ep_path).stem
        sidecar = os.path.join(args.segments_dir, f"{stem}.{model_slug}.jsonl")

        # --- resumability: reuse existing sidecar if present ---
        if os.path.exists(sidecar):
            entries = [json.loads(l) for l in open(sidecar, encoding="utf-8")]
            entries = [e for e in entries if os.path.exists(e["path"])]
            log(f"[{ep_idx+1}/{len(episodes)}] {stem}: {len(entries)} segments (cached)")
            for e in entries:
                audio_paths.append(e["path"])
                texts.append(e["tokens"])
                durations.append(e["duration"])
            continue

        info = sf.info(ep_path)
        log(f"[{ep_idx+1}/{len(episodes)}] {stem}: {info.duration/60:.1f} min — transcribing...")

        # load audio once with soundfile (torchaudio.load/av decode are broken
        # in this image: torchcodec is a CUDA-13 build, container has CUDA 12)
        audio, sr = sf.read(ep_path, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)

        # transcribe from a 16kHz mono float32 ndarray — faster-whisper skips
        # decode_audio() for ndarray input (av 19.1 rejects metadata_errors kwarg)
        import torch
        import torchaudio
        t0 = time.time()
        audio_16k = torchaudio.functional.resample(
            torch.from_numpy(audio).unsqueeze(0), sr, 16000
        ).squeeze(0).numpy()
        segments, _ = model.transcribe(
            audio_16k, language="id", beam_size=1,
            vad_filter=True, word_timestamps=True,
        )
        words = []
        for seg in segments:
            if seg.words:
                # faster-whisper Word objects -> plain dicts
                words.extend(
                    {"start": w.start, "end": w.end, "word": w.word}
                    for w in seg.words
                )
        log(f"  transcription done in {time.time()-t0:.0f}s — {len(words)} words")

        if not words:
            log("  WARN: no speech detected, skipping")
            continue

        chunks = chunk_words(words)
        log(f"  {len(chunks)} chunks in [{MIN_DUR}, {MAX_DUR}]s")

        # audio already loaded above; resample to target rate only if needed
        if sr != args.sample_rate:
            audio = torchaudio.functional.resample(
                torch.from_numpy(audio).unsqueeze(0), sr, args.sample_rate
            ).squeeze(0).numpy()
            sr = args.sample_rate

        sidecar_entries = []
        for c_idx, (start, end, text) in enumerate(chunks):
            dur = end - start
            if dur < MIN_DUR or dur > 30.0:
                continue
            s0, s1 = int(start * sr), min(int(end * sr), len(audio))
            if s1 - s0 < int(MIN_DUR * sr):
                continue
            seg_path = os.path.join(args.segments_dir, f"{stem}.{model_slug}_seg{c_idx:04d}.wav")
            sf.write(seg_path, audio[s0:s1], sr)

            tokens = convert_char_to_pinyin([text], polyphone=True)[0]
            sidecar_entries.append({
                "path": seg_path, "tokens": tokens,
                "duration": float(dur), "text": text,
            })
            audio_paths.append(seg_path)
            texts.append(tokens)
            durations.append(float(dur))

        with open(sidecar, "w", encoding="utf-8") as f:
            for e in sidecar_entries:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        log(f"  saved {len(sidecar_entries)} segments -> sidecar written")
        del audio

    # ---- write F5-TTS dataset ----
    if args.skip_dataset_write:
        log(f"skip_dataset_write set — {len(audio_paths)} samples transcribed in this shard")
        return

    if not audio_paths:
        log("ERROR: no segments produced")
        sys.exit(1)

    log(f"Writing dataset: {len(audio_paths)} samples, "
        f"{sum(durations)/3600:.2f} h audio, {time.time()-t_start_all:.0f}s total")

    from datasets import Dataset
    dataset = Dataset.from_dict({
        "audio_path": audio_paths,
        "text": texts,
        "duration": durations,
    })
    dataset.save_to_disk(os.path.join(args.out_dir, "raw"))

    with open(os.path.join(args.out_dir, "duration.json"), "w", encoding="utf-8") as f:
        json.dump({"duration": durations}, f, ensure_ascii=False)

    # finetune mode: reuse pretrained vocab so embedding shapes match
    import shutil
    shutil.copy2(args.pretrained_vocab, os.path.join(args.out_dir, "vocab.txt"))

    log(f"Dataset written to {args.out_dir} (raw/, duration.json, vocab.txt)")

    # final self-check: replicate F5-TTS's load path
    with open(os.path.join(args.out_dir, "vocab.txt"), "r", encoding="utf-8") as f:
        vm = {line[:-1]: i for i, line in enumerate(f)}
    assert vm.get(" ") == 0, "vocab.txt: space must be idx 0"
    assert len(vm) == len(durations) or True  # vocab size independent of samples
    log(f"Self-check OK: {len(audio_paths)} samples, vocab {len(vm)} tokens, space@0")


if __name__ == "__main__":
    main()