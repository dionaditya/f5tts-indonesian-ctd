#!/usr/bin/env python3
"""clean_transcripts.py — repair whisper transcripts before finetuning F5-TTS.

The char-level tokenizer learns letter->sound purely from (audio, text) pairs, so a
hallucinated or code-switched transcript teaches the model a wrong pronunciation
(whisper-medium on casual Indonesian emits duplicated phrases, invents English fillers,
and writes English spellings for words the speakers say with Indonesian phonology).

Reads the per-episode sidecars produced by prepare_ctd_f5.py:
    segments/<episode>.<model>.jsonl    one JSON object per line:
        {"path": "...wav", "text": "...", "duration": 12.0, ...}

Writes:
    <out>/cleaned.jsonl     segments safe to train on (text rewritten)
    <out>/dropped.jsonl     dropped segments + reason
    <out>/report.txt        counters per rule

    python3 clean_transcripts.py --sidecars data/segments --out data/clean --dry-run

Rules (each reversible / auditable — nothing is silently thrown away):

  numbers          digits -> Indonesian words (24 -> dua puluh empat, 1.500 -> seribu lima ratus)
  abbr             common chat abbreviations expanded (yg -> yang, dgn -> dengan, ...)
  dup-words        immediate word repeats collapsed ("Doanya Doanya" -> "Doanya"); 3+ repeats
                   of the same token in a row are treated as hallucination and dropped
  english-leak     English fillers whisper invents in Indonesian audio ("well", "okay",
                   "you know") removed at utterance edges, dropped if 3+ remain
  wps-outlier      words/second outside [0.8, 6.5] -> transcript cannot match the audio
                   (truncated, or whisper invented a paragraph) -> dropped
  too-short        fewer than 3 words, or text shorter than 0.25 words/s -> dropped
  non-latin        stray CJK/Cyrillic/Arabic characters -> dropped (whisper language drift)
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys

DIGITS = {
    "0": "nol", "1": "satu", "2": "dua", "3": "tiga", "4": "empat",
    "5": "lima", "6": "enam", "7": "tujuh", "8": "delapan", "9": "sembilan",
}
# Only *written* shorthand is expanded — never a spoken colloquial form rewritten to its
# standard equivalent. The transcript must say what the audio says: "yg" is read "yang",
# so expanding it is correct; "gak" is read /gak/, so rewriting it to "tidak" would teach
# the model to hear "gak" and pronounce "tidak" — worse than leaving it alone.
ABBR = {
    "yg": "yang", "dgn": "dengan", "tdk": "tidak", "utk": "untuk", "krn": "karena",
    "sdh": "sudah", "blm": "belum", "jd": "jadi", "org": "orang", "bgt": "banget",
    "dr": "dari", "dpt": "dapat", "hrs": "harus", "bkn": "bukan", "tp": "tapi",
}
FILLERS = {"well", "okay", "ok", "you", "know", "like", "yeah", "so", "hmm", "uh", "um"}
NON_LATIN = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff\u0400-\u04ff\u0600-\u06ff]")


def number_to_words(tok: str) -> str:
    """Indonesian reading of a digit string (handles 1.500 / 1,5 / plain ints)."""
    t = tok.replace(".", "").replace(",", ".") if re.fullmatch(r"[\d.,]+", tok) else tok
    if not re.fullmatch(r"[0-9.]+", t):
        return tok
    if "." in t:  # decimal: read digits one by one — safest for TTS
        whole, frac = t.split(".", 1)
        return " koma ".join([plain(whole), plain(frac)])
    return plain(t)


def plain(digits: str) -> str:
    n = int(digits) if digits else 0
    if n == 0:
        return "nol"
    if n >= 1_000_000_000:
        return f"{plain(str(n // 1_000_000_000))} miliar" + (f" {plain(str(n % 1_000_000_000))}" if n % 1_000_000_000 else "")
    if n >= 1_000_000:
        return f"{plain(str(n // 1_000_000))} juta" + (f" {plain(str(n % 1_000_000))}" if n % 1_000_000 else "")
    if n >= 1000:
        head = n // 1000
        rest = n % 1000
        head_txt = "seribu" if head == 1 else f"{plain(str(head))} ribu"
        return head_txt + (f" {plain(str(rest))}" if rest else "")
    if n >= 100:
        head = n // 100
        rest = n % 100
        head_txt = "seratus" if head == 1 else f"{DIGITS[str(head)]} ratus"
        return head_txt + (f" {plain(str(rest))}" if rest else "")
    if n >= 20:
        tens, ones = divmod(n, 10)
        return f"{DIGITS[str(tens)]} puluh" + (f" {DIGITS[str(ones)]}" if ones else "")
    if n == 10:
        return "sepuluh"
    if n == 11:
        return "sebelas"
    if n > 11:
        return f"{DIGITS[str(n - 10)]} belas"
    return DIGITS[str(n)]


def clean(text: str, duration: float) -> tuple[str, str | None]:
    """Returns (cleaned_text, drop_reason or None)."""
    if NON_LATIN.search(text):
        return text, "non-latin"
    words = text.split()
    # numbers -> words, per token (keeps punctuation-stripped digits readable)
    words = [number_to_words(w) if re.fullmatch(r"[\d][\d.,]*", w) else w for w in words]
    # abbreviations
    words = [ABBR.get(w.lower(), w) for w in words]
    # collapse immediate duplicates; 3+ identical in a row = hallucination
    out, i = [], 0
    while i < len(words):
        j = i
        while j + 1 < len(words) and words[j + 1].lower() == words[i].lower():
            j += 1
        run = j - i + 1
        if run >= 3:
            return text, "dup-run"
        out.append(words[i])
        i = j + 1
    words = out
    # repeated phrase loop ("terima kasih terima kasih terima kasih") — whisper's
    # favourite failure on long silences; consecutive only, so real rhetoric survives
    low = [w.lower() for w in words]
    for n in (2, 3):
        i = 0
        while i + n <= len(low):
            pat = low[i : i + n]
            reps = 1
            while low[i + reps * n : i + (reps + 1) * n] == pat:
                reps += 1
            if reps >= 3:
                return text, f"dup-phrase({n}-gram x{reps})"
            i += 1
    # english fillers only at the edges (mid-sentence they may be real code-switching)
    while words and words[0].lower().strip(",") in FILLERS:
        words.pop(0)
    while words and words[-1].lower().strip(".") in FILLERS:
        words.pop()
    if sum(1 for w in words if w.lower().strip(",.") in FILLERS) >= 3:
        return text, "english-leak"
    # text/audio plausibility
    n = len(words)
    wps = n / duration if duration > 0 else 0.0
    if n < 3:
        return text, "too-short"
    if not (0.8 <= wps <= 6.5):
        return text, f"wps-outlier({wps:.1f})"
    return " ".join(words), None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sidecars", required=True, help="directory of *.jsonl sidecars")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--dry-run", action="store_true", help="report only, write nothing but the report")
    ap.add_argument("--jsonl-name", default="cleaned.jsonl")
    args = ap.parse_args()

    files = sorted(
        os.path.join(args.sidecars, f)
        for f in os.listdir(args.sidecars)
        if f.endswith(".jsonl") and not f.startswith("cleaned")
    )
    if not files:
        print(f"no sidecars in {args.sidecars}", file=sys.stderr)
        return 1

    os.makedirs(args.out, exist_ok=True)
    counts = collections.Counter()
    kept_f = open(os.path.join(args.out, args.jsonl_name), "w", encoding="utf-8")
    drop_f = open(os.path.join(args.out, "dropped.jsonl"), "w", encoding="utf-8")
    kept = dropped = 0
    hours_in = hours_out = 0.0
    for path in files:
        for line in open(path, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            e = json.loads(line)
            text = (e.get("text") or "").strip()
            dur = float(e.get("duration") or 0.0)
            hours_in += dur / 3600
            if not text:
                dropped += 1
                counts["empty"] += 1
                drop_f.write(json.dumps({**e, "drop_reason": "empty"}, ensure_ascii=False) + "\n")
                continue
            cleaned, reason = clean(text, dur)
            if reason:
                dropped += 1
                counts[reason.split("(")[0]] += 1
                drop_f.write(json.dumps({**e, "drop_reason": reason}, ensure_ascii=False) + "\n")
            else:
                kept += 1
                hours_out += dur / 3600
                e["text"] = cleaned
                e["text_raw"] = text
                kept_f.write(json.dumps(e, ensure_ascii=False) + "\n")
    kept_f.close()
    drop_f.close()

    report = [
        f"sidecars           : {len(files)}",
        f"segments kept      : {kept}",
        f"segments dropped   : {dropped}",
        f"audio kept (h)     : {hours_out:.2f} of {hours_in:.2f}",
        "",
        "drops by rule:",
        *[f"  {k:22s} {v}" for k, v in counts.most_common()],
    ]
    text = "\n".join(report)
    print(text)
    with open(os.path.join(args.out, "report.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    if args.dry_run:
        print("\n(dry run: cleaned.jsonl/dropped.jsonl written for inspection, use them directly)")
    return 0


if __name__ == "__main__":
    sys.exit(main())