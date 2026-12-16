# Generated samples

Each `sample_*.wav` is 24 kHz mono, produced by the 15-epoch finetuned checkpoint
(`F5TTS_ctd_15ep_fp16.safetensors`, best of three takes, `--nfe_step 48`).

- `refs/ref_*.wav` — the reference clip the voice was cloned from (10–12 s podcast segment)
- `refs/ref_*.txt` — that clip's transcript, as fed to the model
- `refs/target_*.txt` — the sentence the sample was asked to say
- `refs/score_*.json` — whisper round-trip similarity that selected the winning take
- `index.html` — the static page served at https://tts.qilion.web.id/
