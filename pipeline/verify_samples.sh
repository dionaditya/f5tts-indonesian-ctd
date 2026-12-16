#!/bin/bash
# verify_samples.sh — round-trip ASR check of the generated samples (intelligibility)
python3 - <<'PY'
import glob, soundfile as sf, torch, torchaudio
from faster_whisper import WhisperModel

exp = {
 "sample_1_formal": "Halo semuanya, ini adalah suara hasil latihan model teks ke ucapan bahasa Indonesia. Terima kasih sudah mendengarkan sampai akhir.",
 "sample_2_casual": "Selamat pagi! Hari ini cuacanya cerah sekali, cocok untuk jalan-jalan pagi sambil menikmati secangkir kopi.",
 "sample_3_announcement": "Pesanan Anda sudah kami terima. Total pembayaran tiga ratus lima puluh ribu rupiah, dan paket akan dikirim besok pagi.",
}
m = WhisperModel("medium", device="cuda", compute_type="float16")
for p in sorted(glob.glob("/workspace/export/samples/*.wav")):
    name = p.split("/")[-1].replace(".wav", "")
    audio, sr = sf.read(p, dtype="float32")
    a16 = torchaudio.functional.resample(torch.from_numpy(audio).unsqueeze(0), sr, 16000).squeeze(0).numpy()
    segs, info = m.transcribe(a16, language="id", beam_size=5)
    text = " ".join(s.text.strip() for s in segs)
    print(f"--- {name} ---")
    print(f"expected : {exp.get(name,'')}")
    print(f"asr said : {text}")
    print(f"rms      : {(audio**2).mean()**0.5:.4f}  dur={len(audio)/sr:.2f}s")
PY
echo "=== VERIFY DONE ==="