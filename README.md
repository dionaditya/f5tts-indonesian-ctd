# Indonesian F5-TTS — finetune on podcast audio (SaladCloud RTX 4090)

Finetune of [F5-TTS v1-Base](https://github.com/SWivid/F5-TTS) on 18 hours of Indonesian
podcast audio (Close The Door / Deddy Corbuzier episodes), yielding a zero-shot-clonable
Indonesian voice. Everything here ran on a single rented RTX 4090 on SaladCloud
(~1 h 30 m of GPU time, ≈ US$0.75).

Samples are in [`samples/`](samples/) — generated speech plus the reference clip each
voice was cloned from, and the ASR score used to pick the best take.

Live page: <https://tts.qilion.web.id/> (static WAVs served by nginx; see `ops/`).

| sample | text | dur | ASR round-trip similarity |
|---|---|---|---|
| `sample_1_formal.wav` | Halo semuanya, ini adalah suara hasil latihan model teks ke ucapan bahasa Indonesia… | 8.5 s | 0.81 |
| `sample_2_casual.wav` | Selamat pagi! Hari ini cuacanya cerah sekali… | 6.3 s | 0.61 |
| `sample_3_announcement.wav` | Pesanan Anda sudah kami terima. Total pembayaran tiga ratus lima puluh ribu rupiah… | 7.7 s | 0.76 |

Honest quality note: intelligible, right prosody, clearly Indonesian — but not natively
clean. Words get slurred intermittently (the 0.61 sample is the worst). 15 epochs on
noisy, multi-speaker podcast audio with music and laughter is the limiting factor, not
the serving path. Next lever is dataset filtering, then more epochs.

## Results

| | |
|---|---|
| corpus | 17 episodes, 18.01 h, 5,205 clips (4–25 s) |
| transcripts | faster-whisper `medium`, fp16, `language="id"`, word timestamps + VAD |
| tokenizer | `pinyin` (char-level passthrough for Latin script), 2,545-token vocab copied from the pretrained English/Chinese model |
| base model | `F5TTS_v1_Base`, `pretrained_model_1250000.safetensors` |
| precision | bf16 autocast (`accelerate_kwargs=dict(mixed_precision="bf16")`) |
| batch | 2400 frames / max 32 samples / grad-accum 2 → ~1,478 updates per epoch |
| schedule | lr 1e-5, 200 warmup updates, 15 epochs total (5 + 10 continuation), ~22,000 updates |
| speed | ~5.3 updates/s, ~4.7 min per epoch |
| memory | ~11 GB VRAM, ~5.3–6.0 GB container RAM (flat — see the OOM note) |
| loss | trains down to ~0.5–0.8 per batch; the curve flattens around epoch 10 |

## Pipeline

```
pipeline/bootstrap.sh            deps (torch cu121, faster-whisper, F5-TTS editable), pretrained weights
pipeline/prepare_ctd_f5.py       episode → whisper transcripts → word-boundary chunks → F5-TTS dataset
pipeline/clean_transcripts.py    repair those transcripts before training (see "Why words get mispronounced")
pipeline/run_v3.sh               parallel prep (4 shards) → dataset build → 5-epoch finetune, auto-restart
pipeline/train_more.sh           continue to 15 total epochs from model_last.pt
pipeline/infer_best.sh           best-of-N sample generation, scored by ASR round-trip
pipeline/export_model.sh         strip optimizer state → fp16 safetensors (674 MB) for inference
pipeline/verify_samples.sh       whisper round-trip check of the generated audio
pipeline/patches/                the three source patches this image needs (see below)
pipeline/config/                 reference F5-TTS finetune config
pipeline/ops/                    status / heartbeat / memory probes used while babysitting the run
ops/make_tts_index.py            renders the static sample page from the WAV directory
ops/nginx-tts.qilion.web.id.conf nginx vhost (HTTPS, audio/wav MIME, Range requests)
```

Reproduce:

```bash
# 1. deps + pretrained weights (~10 min)
saladcloud cg ssh tts-gpu -- bash /workspace/f5_bundle/bootstrap.sh   # or run it from the container shell

# 2. dataset + first 5 epochs (detached; survives ssh disconnects)
scp pipeline/*.sh pipeline/prepare_ctd_f5.py root@<instance>:<ssh_port>:/workspace/f5_bundle/
ssh -p <port> root@<instance> 'bash /workspace/f5_bundle/run_v3.sh'

# 3. continue to 15 epochs
ssh -p <port> root@<instance> 'TOTAL_EPOCHS=15 bash /workspace/f5_bundle/train_more.sh'

# 4. samples + weights
ssh -p <port> root@<instance> 'bash /workspace/f5_bundle/infer_best.sh'
ssh -p <port> root@<instance> 'bash /workspace/f5_bundle/export_model.sh'
scp -P <port> root@<instance>:/workspace/export/F5TTS_ctd_15ep_fp16.safetensors .
```

`run_v3.sh` and `train_more.sh` are meant to be launched detached
(`setsid nohup … < /dev/null &`); each training invocation resumes from
`ckpts/ctd_smoke/model_last.pt`, so the auto-restart loop is free.

## Four failures worth knowing about

1. **`torchaudio.load` is dead in this image.** The shipped torchcodec is a CUDA-13 build
   against a CUDA-12 image: `OSError: Could not load .../libtorchcodec_image.so`. Every
   load site must go through soundfile — `CustomDataset.__getitem__` in
   `f5_tts/model/dataset.py` *and* `preprocess_ref_audio_text` in
   `f5_tts/infer/utils_infer.py`. Miss the second one and training succeeds while sample
   generation dies. See `pipeline/patches/`.
2. **Checkpoint frequency OOMs the container.** F5-TTS defaults (`save_per_updates 200`,
   `last_per_updates 100`) write a 5.4 GB checkpoint every ~20 s at 9 updates/s. The page
   cache blows past the container's RAM allotment and the kernel kills training mid-epoch
   with no traceback (this repo's first run died at epoch 2/5, update 4,302). Fix:
   `--save_per_updates 1200 --last_per_updates 600 --keep_last_n_checkpoints 2`, after
   which RAM stays flat for the entire run. Watch `logs/mem_*.log`.
3. **`num_workers` is 16 and not a CLI flag.** `finetune_cli.py` calls
   `trainer.train(train_dataset, resumable_with_seed=666)` — no `num_workers`, so the
   trainer default of 16 persistent loaders is forked. Patch the call to `num_workers=4`.
4. **`--finetune` resumes automatically.** `Trainer.load_checkpoint` reads `model_last.pt`
   and derives `start_epoch` from the stored `update` count, so restarting the same
   command after a kill continues where it stopped (that is why `train_more.sh` can just
   raise `--epochs`).

## Parallel transcription

faster-whisper `medium` is ~33× realtime but latency-bound per episode (~95–145 s per
50–90 min episode), so a sequential pass over 17 episodes costs ~30 min of idle GPU.
`prepare_ctd_f5.py` takes `--shard_index i --num_shards N --skip_dataset_write` and
processes `episodes[i::N]`; per-episode sidecars make it resumable. Four shards (≈9 GB
VRAM, 98 % utilisation) cut the remaining work from ~14 min to ~6, then a final
non-sharded run builds the dataset from cached sidecars in seconds.

## Why the samples are best-of-N

Reference-clip choice dominates zero-shot quality far more than NFE steps. `infer_best.sh`
synthesizes each sentence from three different 10–12 s references, transcribes every take
with whisper, and keeps the highest `difflib` similarity to the target sentence. On the
same checkpoint the spread was 0.44 → 0.81 similarity, i.e. the worst reference was
unusable. `--nfe_step 48`, `--cfg_strength 2.0` was the quality/latency sweet spot.

## Model

`F5TTS_ctd_15ep_fp16.safetensors` — 674 MB, fp16 EMA weights, 366 tensors
(sha256 `dbd46ec247eff0c77175062c43237e3037eac03fa1c1b4f676475f7e53696ec1`).
Not committed to git (GitHub's 100 MB blob limit); grab it from the
[v1.0 release](https://github.com/dionaditya/f5tts-indonesian-ctd/releases/tag/v1.0)
or rebuild it with `pipeline/export_model.sh`. Load with:

```bash
python -m f5_tts.infer.infer_cli -m F5TTS_v1_Base \
  -p F5TTS_ctd_15ep_fp16.safetensors -v data/Emilia_ZH_EN_pinyin/vocab.txt \
  -r ref.wav -s "reference transcript" -t "Teks yang mau diucapkan." -o out
```

## Why words get mispronounced (uji → "yuji", page → "paji")

F5-TTS tokenizes Latin text **character by character** — there is no G2P, no lexicon, no
phoneme vocabulary, so every letter→sound mapping is inferred purely from (audio, text)
pairs. Three consequences:

1. **Whisper noise becomes pronunciation law.** whisper-medium on casual code-switching
   Indonesian duplicates phrases and invents English fillers; a real training transcript
   here read "Doanya Doanya … Well Beda sama kakaknya selalu". Training on that teaches the
   model a wrong mapping. `pipeline/clean_transcripts.py` drops exactly those segments
   (dup-runs, dup-phrase loops, words/second outliers, language drift) and expands written
   shorthand — but deliberately does *not* rewrite spoken colloquials ("gak" → "tidak"
   would teach the model to hear /gak/ and say "tidak").
2. **Code-switching is trained in.** Speakers read English spellings with Indonesian
   phonology, so the audio says /pej/ while the text says "page" — the model learns
   g→/dʒ/ in that position, which is how "page" comes out "paji".
3. **Glide insertion can be faithful, not broken.** Indonesian inserts [j]/[w] before
   vowels ("uang" → [waŋ]); "uji" → "yuji" may be the model copying 17 speakers rather
   than misreading the text.

The structural fix, if nativeness matters: replace the char tokenizer with a G2P/phone
tokenizer (espeak-ng `id` phonemes) so pronunciation is supervised instead of guessed.
More epochs on dirty transcripts does not fix wrong supervision.

## Weights: baseline and finetune

Both downloadable — [release v1.0](https://github.com/dionaditya/f5tts-indonesian-ctd/releases/tag/v1.0)
or <https://tts.qilion.web.id/models>:

| file | what | size | sha256 |
|---|---|---|---|
| `F5TTS_ctd_15ep_fp16.safetensors` | finetune, 15 epochs, fp16 EMA | 674.2 MB | `dbd46ec2…96ec1` |
| `F5TTS_v1_Base_model_1250000.safetensors` | upstream baseline, untouched fp32 | 1348.4 MB | `670900fd…6a38` |

See [models/README.md](models/README.md).

## Running inference

- **Mac (Apple Silicon, incl. M5):** [mac/README.md](mac/README.md) — `bash mac/setup_mac.sh`
  then `./tts_mac.sh "Teks."`.
- **Browser, no install:** <https://tts.qilion.web.id/generate> — text + voice picker,
  custom reference upload or microphone recording, job queue on the VPS CPU.
- **CLI on any box:** [INFERENCE.md](INFERENCE.md). Short version, on a CPU-only box (measured: 141 s for
4.45 s of audio at `--nfe_step 16`, ASR round-trip 0.87):

```bash
./inference/tts.sh "Selamat pagi, ini uji coba model bahasa Indonesia." out.wav
```

On a GPU it is the same command with `DEVICE=cuda`, ~9 s per sentence. `inference/tts_run.py`
exists because the torchcodec wheel shipped with f5-tts cannot load on these images —
it substitutes soundfile for `torchaudio.load` before the model loads.

## Notes on the corpus

Training audio is third-party podcast content and is **not** redistributed here; the
samples are short generated clips plus the reference segments they clone, included for
evaluation. Check the underlying content's terms before any commercial use of the voice.