#!/bin/bash
# infer_best.sh — best-of-N sample generation: for each target text, synthesize with
# several reference clips, ASR-score each output against the expected sentence, and
# keep the best-scoring take. Runs on the GPU box; outputs to /workspace/export/samples.
set -u
say() { echo "[$(date '+%m-%d %H:%M:%S')] $*"; }

CKPT=/opt/F5-TTS/ckpts/ctd_smoke/model_last.pt
VOCAB=/opt/F5-TTS/data/Emilia_ZH_EN_pinyin/vocab.txt
WORK=/workspace/export/work
OUT=/workspace/export/samples
mkdir -p "$WORK" "$OUT"

# 6 candidate references (10-12 s, one per episode, deterministic pick)
python3 - <<'PY' > "$WORK/refs.tsv"
import glob, json
picks, seen = [], set()
for f in sorted(glob.glob("/data/smoke_test/segments/*.medium.jsonl")):
    ep = f.split("/")[-1].rsplit(".", 2)[0]
    if ep in seen:
        continue
    best = None
    for line in open(f, encoding="utf-8"):
        e = json.loads(line)
        if 9.5 <= e["duration"] <= 12.0 and (best is None or e["duration"] > best["duration"]):
            best = e
    if best:
        seen.add(ep)
        picks.append(best)
    if len(picks) == 6:
        break
for i, p in enumerate(picks):
    print(f'{i}\t{p["path"]}\t{(p.get("text") or "").strip()}')
PY
say "candidate refs: $(wc -l < "$WORK/refs.tsv")"

NAMES=(sample_1_formal sample_2_casual sample_3_announcement)
TEXTS=(
"Halo semuanya, ini adalah suara hasil latihan model teks ke ucapan bahasa Indonesia. Terima kasih sudah mendengarkan sampai akhir."
"Selamat pagi! Hari ini cuacanya cerah sekali, cocok untuk jalan-jalan pagi sambil menikmati secangkir kopi."
"Pesanan Anda sudah kami terima. Total pembayaran tiga ratus lima puluh ribu rupiah, dan paket akan dikirim besok pagi."
)

cd /opt/F5-TTS || exit 1
for i in 0 1 2; do
  name=${NAMES[$i]}; text=${TEXTS[$i]}
  say "=== $name: generating candidates ==="
  rm -f "$WORK/${name}_cands.tsv"
  n=0
  while IFS=$'\t' read -r ridx ref reftext; do
    [ $n -ge 3 ] && break
    cand="$WORK/${name}_cand${ridx}.wav"
    python3 -m f5_tts.infer.infer_cli \
      -m F5TTS_v1_Base -p "$CKPT" -v "$VOCAB" \
      -r "$ref" -s "$reftext" -t "$text" \
      -o "$WORK" -w "$(basename "$cand")" \
      --device cuda --nfe_step 48 --cfg_strength 2.0 --remove_silence \
      > "$WORK/gen_${name}_${ridx}.log" 2>&1 || { say "  gen $ridx failed"; continue; }
    printf '%s\t%s\t%s\n' "$cand" "$ref" "$reftext" >> "$WORK/${name}_cands.tsv"
    n=$((n + 1))
    say "  candidate $n (ref $ridx) done"
  done < "$WORK/refs.tsv"

  # score candidates by ASR similarity, keep the best
  BEST=$(python3 - "$WORK/${name}_cands.tsv" "$text" <<'PY'
import sys, difflib, re, soundfile as sf, torch, torchaudio
from faster_whisper import WhisperModel

cands_file, expected = sys.argv[1], sys.argv[2]
def norm(s):
    return re.sub(r"[^a-z ]", "", s.lower()).split()

m = WhisperModel("medium", device="cuda", compute_type="float16")
best = None
for line in open(cands_file, encoding="utf-8"):
    path, ref, reftext = line.rstrip("\n").split("\t")
    audio, sr = sf.read(path, dtype="float32")
    a16 = torchaudio.functional.resample(torch.from_numpy(audio).unsqueeze(0), sr, 16000).squeeze(0).numpy()
    segs, _ = m.transcribe(a16, language="id", beam_size=5)
    heard = " ".join(s.text.strip() for s in segs)
    sim = difflib.SequenceMatcher(None, norm(expected), norm(heard)).ratio()
    print(f"  {path}: sim={sim:.3f} :: {heard[:110]}", file=sys.stderr)
    if best is None or sim > best[0]:
        best = (sim, path, ref, reftext)
print(best[0], best[1], best[2], best[3], sep="\t")
PY
)
  sim=$(echo "$BEST" | cut -f1); src=$(echo "$BEST" | cut -f2)
  ref=$(echo "$BEST" | cut -f3); reftext=$(echo "$BEST" | cut -f4)
  say "  best: $src (sim $sim)"
  cp -f "$src" "$OUT/$name.wav"
  cp -f "$ref" "/workspace/export/refs/ref_$name.wav"
  echo "$reftext" > "/workspace/export/refs/ref_$name.txt"
  echo "$text" > "/workspace/export/refs/target_$name.txt"
  echo "{\"sample\": \"$name\", \"sim\": $sim, \"source\": \"$src\"}" > "/workspace/export/refs/score_$name.json"
done

say "=== final outputs ==="
ls -la "$OUT"
python3 - <<'PY'
import glob, json, soundfile as sf
for p in sorted(glob.glob("/workspace/export/samples/*.wav")):
    print(f"{p}: {sf.info(p).duration:.2f}s")
for p in sorted(glob.glob("/workspace/export/refs/score_*.json")):
    print(open(p).read().strip())
PY
say "=== INFER BEST DONE ==="