#!/usr/bin/env python3
"""Build /var/www/tts/index.html from the WAVs in /var/www/tts/samples.

Per-sample metadata comes from samples/meta/<name>.json:
    {"label": "...", "text": "...", "note": "...", "asr": 0.87, "group": "gpu|cpu"}
Falls back to the built-in table, then to the bare filename. GPU cards render first.
"""
import glob, html, json, os, subprocess, wave

ROOT = "/var/www/tts"
SAMPLES = os.path.join(ROOT, "samples")
REFS = os.path.join(ROOT, "refs")
META_DIR = os.path.join(SAMPLES, "meta")

FALLBACK = {
    "sample_1_formal.wav": ("Formal / netral", "Halo semuanya, ini adalah suara hasil latihan model teks ke ucapan bahasa Indonesia. Terima kasih sudah mendengarkan sampai akhir.", ""),
    "sample_2_casual.wav": ("Santai / pagi hari", "Selamat pagi! Hari ini cuacanya cerah sekali, cocok untuk jalan-jalan pagi sambil menikmati secangkir kopi.", ""),
    "sample_3_announcement.wav": ("Pengumuman / CS", "Pesanan Anda sudah kami terima. Total pembayaran tiga ratus lima puluh ribu rupiah, dan paket akan dikirim besok pagi.", ""),
}


def dur(path):
    try:
        with wave.open(path) as w:
            return w.getnframes() / float(w.getframerate())
    except Exception:
        return 0.0


def load_meta(name):
    key = name[:-4] if name.endswith(".wav") else name
    label, text, note = FALLBACK.get(name, (key, "", ""))
    asr, group = None, "gpu"
    p = os.path.join(META_DIR, key + ".json")
    if os.path.exists(p):
        m = json.load(open(p, encoding="utf-8"))
        label, text, note = m.get("label", label), m.get("text", text), m.get("note", note)
        asr, group = m.get("asr", asr), m.get("group", group)
    else:
        sf = os.path.join(REFS, "score_" + key + ".json")
        if os.path.exists(sf):
            try:
                asr = json.load(open(sf, encoding="utf-8")).get("sim")
            except Exception:
                asr = None
    return label, text, note, asr, group


def card(name):
    path = os.path.join(SAMPLES, name)
    d, size = dur(path), os.path.getsize(path) / 1024
    label, text, note, asr, group = load_meta(name)
    asr_html = f' · ASR round-trip <strong>{asr:.2f}</strong>' if isinstance(asr, (int, float)) else ""
    note_html = f'<p class="note">{html.escape(note)}</p>' if note else ""
    badge = ('<span class="badge cpu">CPU · VPS</span>' if group == "cpu"
             else '<span class="badge">GPU · RTX 4090</span>')
    ref = os.path.join(REFS, "ref_" + name)
    refbody = ""
    if os.path.exists(ref):
        rtxt = ref[:-4] + ".txt"
        rtext = open(rtxt, encoding="utf-8").read().strip() if os.path.exists(rtxt) else ""
        refbody = f"""
      <div class="ref"><strong>reference clip used (voice source)</strong>
        <audio controls preload="none" src="/refs/{html.escape(os.path.basename(ref))}"></audio>
        <div class="q">“{html.escape(rtext)}”</div></div>"""
    return f"""
    <section class="card">
      <h2>{html.escape(label)} {badge}</h2>
      <p class="q">“{html.escape(text)}”</p>
      <audio controls preload="metadata" src="/samples/{html.escape(name)}"></audio>
      <p class="meta">{d:.2f}s · {size:.0f} KB · 24 kHz mono{asr_html} ·
        <a href="/samples/{html.escape(name)}" download>download wav</a></p>
      {note_html}
      {refbody}
    </section>"""


files = sorted(glob.glob(os.path.join(SAMPLES, "*.wav")))
gpu = [f for f in files if load_meta(os.path.basename(f))[4] == "gpu"]
cpu = [f for f in files if load_meta(os.path.basename(f))[4] == "cpu"]
cards = "\n".join(card(os.path.basename(f)) for f in gpu + cpu)
total = len(files)

page = f"""<!doctype html>
<html lang="id"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>F5-TTS Bahasa Indonesia — finetuned samples</title>
<style>
  :root {{ color-scheme: dark; }}
  body {{ margin:0; font-family:system-ui,-apple-system,Segoe UI,sans-serif; background:#0b0d12; color:#e8ecf1; }}
  header {{ padding:2.2rem 1.4rem 1.2rem; max-width:820px; margin:0 auto; }}
  h1 {{ margin:0 0 .4rem; font-size:1.55rem; letter-spacing:-.01em; }}
  .sub {{ color:#93a1b3; font-size:.92rem; line-height:1.55; }}
  .sub code {{ background:#171c26; padding:.1rem .35rem; border-radius:4px; }}
  main {{ max-width:820px; margin:0 auto; padding:0 1.4rem 3rem; }}
  .card {{ background:#141924; border:1px solid #202836; border-radius:12px; padding:1.1rem 1.2rem; margin:0 0 1rem; }}
  h2 {{ margin:.1rem 0 .5rem; font-size:1.02rem; color:#c9d7ea; font-weight:600; }}
  .badge {{ font-size:.62rem; text-transform:uppercase; letter-spacing:.06em; padding:.15rem .4rem;
            border-radius:4px; background:#1d2c44; color:#7fb0ff; vertical-align:middle; margin-left:.3rem; }}
  .badge.cpu {{ background:#2c2417; color:#e0b070; }}
  .q {{ color:#9fb0c6; font-size:.9rem; line-height:1.5; margin:.2rem 0 .8rem; }}
  .note {{ color:#7d8da3; font-size:.82rem; line-height:1.5; margin:.5rem 0 0;
           border-left:2px solid #2a3446; padding-left:.6rem; }}
  audio {{ width:100%; margin:.2rem 0; }}
  .meta {{ color:#6f7f95; font-size:.78rem; margin:.5rem 0 0; }}
  .meta a {{ color:#6ea8fe; }}
  .ref {{ margin-top:.9rem; padding-top:.8rem; border-top:1px dashed #232c3b; }}
  .ref strong {{ display:block; font-size:.75rem; text-transform:uppercase;
                 letter-spacing:.06em; color:#6f7f95; margin-bottom:.4rem; }}
  footer {{ max-width:820px; margin:0 auto; padding:0 1.4rem 3rem; color:#5d6b80;
            font-size:.78rem; line-height:1.6; }}
</style></head>
<body>
<header>
  <h1>Bahasa Indonesia TTS — finetuned F5-TTS</h1>
  <div class="sub">
    {total} samples from an F5-TTS v1-Base checkpoint finetuned on 18&nbsp;h of Indonesian
    podcast audio (15 epochs, whisper-medium transcripts). The voice is cloned zero-shot
    from a reference clip; every card shows the output, the whisper round-trip score of
    that output, and the reference it was cloned from.
    <br><br>The <strong>CPU · VPS</strong> card was generated on this server (no GPU) with
    the same fp16 weights and <code>--nfe_step 16</code>, to verify the released model
    loads and speaks outside the training box.
  </div>
</header>
<main>
{cards}
</main>
<footer>
  Model: <a href="https://github.com/dionaditya/f5tts-indonesian-ctd/releases/tag/v1.0">f5tts-indonesian-ctd v1.0</a>
  · <a href="/generate"><strong>generate your own audio</strong></a>
  · <a href="/models.html">model files (baseline + finetuned)</a>
  · raw files <code>/samples/*.wav</code> · references <code>/refs/*.wav</code>
</footer>
</body></html>
"""
open(os.path.join(ROOT, "index.html"), "w", encoding="utf-8").write(page)
subprocess.run(["chown", "-R", "www-data:www-data", ROOT], check=False)
print(f"index.html written: {total} samples ({len(gpu)} gpu, {len(cpu)} cpu)")