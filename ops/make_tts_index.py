#!/usr/bin/env python3
"""Build /var/www/tts/index.html from whatever WAVs are in /var/www/tts/samples."""
import glob, html, os, subprocess, wave

ROOT = "/var/www/tts"
SAMPLES = os.path.join(ROOT, "samples")
REFS = os.path.join(ROOT, "refs")

META = {
    "sample_1_formal.wav": ("Formal / netral", "Halo semuanya, ini adalah suara hasil latihan model teks ke ucapan bahasa Indonesia. Terima kasih sudah mendengarkan sampai akhir."),
    "sample_2_casual.wav": ("Santai / pagi hari", "Selamat pagi! Hari ini cuacanya cerah sekali, cocok untuk jalan-jalan pagi sambil menikmati secangkir kopi."),
    "sample_3_announcement.wav": ("Pengumuman / CS", "Pesanan Anda sudah kami terima. Total pembayaran tiga ratus lima puluh ribu rupiah, dan paket akan dikirim besok pagi."),
}


def dur(path):
    try:
        with wave.open(path) as w:
            return w.getnframes() / float(w.getframerate())
    except Exception:
        return 0.0


def row(name):
    path = os.path.join(SAMPLES, name)
    d = dur(path)
    size = os.path.getsize(path) / 1024
    label, text = META.get(name, (name, ""))
    score_file = os.path.join(REFS, "score_" + name.replace(".wav", ".json"))
    score = None
    if os.path.exists(score_file):
        try:
            import json
            score = json.load(open(score_file, encoding="utf-8")).get("sim")
        except Exception:
            score = None
    score_html = (f' · ASR round-trip similarity <strong>{score:.2f}</strong>' if isinstance(score, float) else "")
    ref = os.path.join(REFS, "ref_" + name)
    ref_txt = ref.replace(".wav", ".txt")
    refbody = ""
    if os.path.exists(ref):
        rtext = open(ref_txt, encoding="utf-8").read().strip() if os.path.exists(ref_txt) else ""
        refbody = f"""
        <div class="ref"><strong>reference clip used (voice source)</strong>
        <audio controls preload="none" src="/refs/{html.escape(os.path.basename(ref))}"></audio>
        <div class="q">“{html.escape(rtext)}”</div></div>"""
    return f"""
    <section class="card">
      <h2>{html.escape(label)}</h2>
      <p class="q">“{html.escape(text)}”</p>
      <audio controls preload="metadata" src="/samples/{html.escape(name)}"></audio>
      <p class="meta">{d:.2f}s · {size:.0f} KB · 24 kHz mono{score_html} ·
        <a href="/samples/{html.escape(name)}" download>download wav</a></p>
      {refbody}
    </section>"""


files = sorted(glob.glob(os.path.join(SAMPLES, "*.wav")))
cards = "\n".join(row(os.path.basename(f)) for f in files)
total = len(files)
page = f"""<!doctype html>
<html lang="id"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>F5-TTS Bahasa Indonesia — finetuned samples</title>
<style>
  :root {{ color-scheme: dark; }}
  body {{ margin:0; font-family:system-ui,-apple-system,Segoe UI,sans-serif;
         background:#0b0d12; color:#e8ecf1; }}
  header {{ padding:2.2rem 1.4rem 1.2rem; max-width:820px; margin:0 auto; }}
  h1 {{ margin:0 0 .4rem; font-size:1.55rem; letter-spacing:-.01em; }}
  .sub {{ color:#93a1b3; font-size:.92rem; line-height:1.55; }}
  .sub code {{ background:#171c26; padding:.1rem .35rem; border-radius:4px; }}
  main {{ max-width:820px; margin:0 auto; padding:0 1.4rem 3rem; }}
  .card {{ background:#141924; border:1px solid #202836; border-radius:12px;
           padding:1.1rem 1.2rem; margin:0 0 1rem; }}
  h2 {{ margin:.1rem 0 .5rem; font-size:1.02rem; color:#c9d7ea; font-weight:600; }}
  .q {{ color:#9fb0c6; font-size:.9rem; line-height:1.5; margin:.2rem 0 .8rem; }}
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
    {total} sample{'s' if total != 1 else ''} generated on an RTX&nbsp;4090 with an
    F5-TTS&nbsp;v1-Base checkpoint finetuned on 18&nbsp;h of Indonesian podcast audio
    (5 epochs, whisper-medium transcripts). Voice is cloned zero-shot from a reference
    clip; each card shows both the output and the reference it was cloned from.
  </div>
</header>
<main>
{cards}
</main>
<footer>
  Generated on the GPU worker, served statically from this host.
  Raw files: <code>/samples/*.wav</code> · references: <code>/refs/*.wav</code>
</footer>
</body></html>
"""
open(os.path.join(ROOT, "index.html"), "w", encoding="utf-8").write(page)
subprocess.run(["chown", "-R", "www-data:www-data", ROOT], check=False)
print(f"index.html written: {total} samples")