#!/usr/bin/env python3
"""pick_ref_clip.py — choose a clean 5-10 s reference window from a long audio file.

Used to turn a YouTube video into a TTS voice reference: the clip must be one speaker,
continuous speech, no music/intro, and its transcript must be exact — the model learns
pronunciation from that pairing.

    python3 pick_ref_clip.py input.wav --out refs/name.wav --window 8 [--center 238]

Prints the chosen window and the transcript, writes <out>.wav (24 kHz mono) and <out>.txt.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import torchaudio


def transcribe(path: Path, model_size: str, language: str):
    from faster_whisper import WhisperModel

    # pass a numpy array, never a path: the PyAV build here rejects
    # metadata_errors= (faster-whisper's decode path) with a TypeError
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    if sr != 16000:
        mono = torchaudio.functional.resample(
            torch.from_numpy(mono).unsqueeze(0), sr, 16000).squeeze(0).numpy()

    model = WhisperModel(model_size, device="cpu", compute_type="int8")
    segs, info = model.transcribe(mono, language=language, beam_size=5,
                                  word_timestamps=True, vad_filter=True)
    words, seg_stats = [], []
    for s in segs:
        seg_stats.append({"start": s.start, "end": s.end, "text": s.text.strip(),
                          "no_speech": round(s.no_speech_prob, 3),
                          "logprob": round(s.avg_logprob, 3)})
        for w in (s.words or []):
            words.append({"w": w.word.strip(), "start": w.start, "end": w.end,
                          "prob": round(w.probability, 3)})
    return words, seg_stats


def windows(words, target: float):
    """Every contiguous run of words that spans target seconds (or the closest to it)."""
    out = []
    for i in range(len(words)):
        for j in range(i + 1, len(words)):
            span = words[j]["end"] - words[i]["start"]
            if span < target * 0.8:
                continue
            if span > target * 1.4:
                break
            run = words[i:j + 1]
            probs = [w["prob"] for w in run]
            out.append({
                "start": run[0]["start"], "end": run[-1]["end"],
                "span": span, "n_words": len(run),
                "min_prob": min(probs), "mean_prob": float(np.mean(probs)),
                "text": " ".join(w["w"] for w in run),
            })
    return out


def segment_windows(segs, target: float):
    """Candidate windows built from whole whisper segments.

    Cutting at segment boundaries avoids the mid-phoneme splices you get when you cut at a
    word timestamp — whisper's word starts run a little late, so a word-boundary cut clips
    the first syllable ("…ini" became "Berini" in one of our picks).
    """
    out = []
    for i in range(len(segs)):
        for j in range(i, len(segs)):
            span = segs[j]["end"] - segs[i]["start"]
            if span < target * 0.7:
                continue
            if span > target * 1.4:
                break
            text = " ".join(sg["text"] for sg in segs[i:j + 1]).strip()
            if len(text) < 15:
                continue
            lp = [sg["logprob"] for sg in segs[i:j + 1]]
            ns = [sg["no_speech"] for sg in segs[i:j + 1]]
            out.append({
                "start": segs[i]["start"], "end": segs[j]["end"], "span": span,
                "n_words": len(text.split()), "min_prob": min(lp), "mean_prob": float(np.mean(lp)),
                "no_speech": max(ns), "text": text, "aligned": "segment",
            })
    return out


def score(cand):
    """Prefer confidence, then a length close to target, then more words."""
    return (cand["min_prob"] * 2 + cand["mean_prob"]) + 0.05 * cand["n_words"] \
        - 0.5 * cand.get("no_speech", 0.0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("--out", required=True)
    ap.add_argument("--window", type=float, default=8.0, help="target seconds (5-10)")
    ap.add_argument("--center", type=float, default=None,
                    help="prefer a window near this timestamp (e.g. the &t= of a YouTube link)")
    ap.add_argument("--language", default="id")
    ap.add_argument("--model", default="small",
                    help="model used to search for candidate windows (small is enough)")
    ap.add_argument("--final-model", default="medium",
                    help="model used to transcribe the chosen clip only (accuracy matters here)")
    ap.add_argument("--top", type=int, default=5)
    args = ap.parse_args()

    src = Path(args.input)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    audio, sr = sf.read(str(src), dtype="float32", always_2d=True)
    mono = audio.mean(axis=1)
    print(f"source: {src.name}  {len(mono)/sr:.1f}s @ {sr} Hz  rms={(mono**2).mean()**0.5:.4f}")

    words, segs = transcribe(src, args.model, args.language)
    if not words:
        print("no words found — is there speech in this file?", file=sys.stderr)
        return 1
    print(f"transcribed: {len(words)} words, {len(segs)} segments")

    cands = segment_windows(segs, args.window)
    if not cands:
        print("  no sentence-aligned window in range; falling back to word windows")
        cands = windows(words, args.window)
    if not cands:
        print("no window of that length found", file=sys.stderr)
        return 1
    if args.center is not None:
        for c in cands:
            c["_dist"] = abs((c["start"] + c["end"]) / 2 - args.center)
        cands.sort(key=lambda c: (c["_dist"] > 60, -score(c)))
    else:
        cands.sort(key=score, reverse=True)

    for c in cands[: args.top]:
        print(f"  {c['start']:7.2f}-{c['end']:7.2f} ({c['span']:.2f}s, {c['n_words']}w, "
              f"minP={c['min_prob']:.2f}) {c['text'][:80]}")
    best = cands[0]
    print(f"\nchosen {best['start']:.2f}-{best['end']:.2f} ({best['span']:.2f}s)")

    # cut with 60 ms of padding, re-sampled to the model's 24 kHz mono
    pad = 0.06
    t0 = max(0.0, best["start"] - pad)
    t1 = best["end"] + pad
    tmp = out.with_suffix(".cut.wav")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-ss", f"{t0:.3f}", "-to", f"{t1:.3f}",
                    "-i", str(src), "-ar", "24000", "-ac", "1", str(tmp)], check=True)

    clip, csr = sf.read(str(tmp), dtype="float32")
    peak = float(np.abs(clip).max())
    rms = float(np.sqrt((clip ** 2).mean()))
    if peak > 0.98:  # gentle attenuation only; never boost, that adds noise
        clip = clip * (0.95 / peak)
        print(f"  attenuated {20*np.log10(0.95/peak):.1f} dB (peak was {peak:.3f})")
    sf.write(str(out), clip, 24000)
    tmp.unlink(missing_ok=True)

    # two-stage: search with a cheap model, then re-transcribe only the 8 s clip with a
    # better one. The reference transcript must be exact, and medium on 8 s costs seconds
    # whereas medium on the full 222 s file costs minutes and ~4 GB of RAM.
    final_text = best["text"]
    try:
        fwords, _ = transcribe(out, args.final_model, args.language)
        if fwords:
            final_text = " ".join(w["w"] for w in fwords)
            if final_text != best["text"]:
                print(f"  final transcript ({args.final_model}) differs from search ({args.model}):")
                print(f"    search: {best['text']}")
                print(f"    final : {final_text}")
    except Exception as e:  # noqa: BLE001 — keep the search text if this fails
        print(f"  final re-transcription failed ({e.__class__.__name__}); using search text",
              file=sys.stderr)
    out.with_suffix(".txt").write_text(final_text, encoding="utf-8")

    info = sf.info(str(out))
    print(f"wrote {out} ({info.duration:.2f}s @ {info.samplerate} Hz, rms={rms:.4f})")
    print(f"transcript: {final_text}")
    (out.with_suffix(".json")).write_text(json.dumps(
        {k: v for k, v in best.items() if not k.startswith("_")} |
        {"source": str(src), "padded": [round(t0, 3), round(t1, 3)],
         "final_text": final_text, "final_model": args.final_model}, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())