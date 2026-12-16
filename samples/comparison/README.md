# Stock F5TTS_v1_Base vs our finetune — matched comparison

Same reference clip, same sentence, same sampler settings (`--nfe_step 16`,
`--cfg_strength 2.0`), VPS CPU. Only the weights differ.

| file | weights | whisper round-trip |
|---|---|---|
| `stock_base.wav` | upstream `F5TTS_v1_Base/model_1250000.safetensors` | 0.76 |
| `finetuned.wav` | this repo, 15 epochs | 0.76 |

Sentence: *"Halo, nama saya Rani. Saya akan membacakan pengumuman singkat untuk semua
peserta rapat hari ini."*

What whisper heard:

- stock base: "Halo nama saya Rani, saya akan **membakar** pengguman singkat untuk semua **pelabur-pelabur** hari ini."
- finetuned: "Halo, nama saya Rani, saya akan **membakakkan** penggumuman **singkatan** untuk peserta rapat hari ini."

Reproduce honestly: n = 1. This does **not** show the finetune is useless — it shows that
single-sentence ASR similarity is too coarse to measure what a finetune changes (prosody,
consistency over many sentences, behaviour on out-of-reference voices, stability on long
text). Do not quote "the finetune scores higher" without a multi-sentence benchmark; on
this one, it did not.
