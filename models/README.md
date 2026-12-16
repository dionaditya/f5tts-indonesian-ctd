# Model files

Both sides of the comparison, downloadable — nothing here is committed to git (GitHub's
100 MB blob limit); the weights live as release assets and are served from
<https://tts.qilion.web.id/models>.

| file | what | size | sha256 |
|---|---|---|---|
| `F5TTS_ctd_15ep_fp16.safetensors` | **finetune** — this project, 15 epochs, fp16 EMA weights (366 tensors) | 674.2 MB | `dbd46ec247eff0c77175062c43237e3037eac03fa1c1b4f676475f7e53696ec1` |
| `F5TTS_v1_Base_model_1250000.safetensors` | **baseline** — upstream F5TTS_v1_Base step 1,250,000, untouched fp32 | 1348.4 MB | `670900fd14e6c458b95da6e9ed317cdb20dbaf7a1c02ac06a05475a9d32b6a38` |

Get them from:

- release <https://github.com/dionaditya/f5tts-indonesian-ctd/releases/tag/v1.0>
- direct: <https://tts.qilion.web.id/models/F5TTS_ctd_15ep_fp16.safetensors>,
  <https://tts.qilion.web.id/models/F5TTS_v1_Base_model_1250000.safetensors>
- upstream baseline also on Hugging Face: `SWivid/F5-TTS` → `F5TTS_v1_Base/model_1250000.safetensors`

Sample comparison between the two (`samples/comparison/`): same reference clip, same
sentence, same sampler settings — whisper round-trip 0.76 for both. The finetune does not
win on that metric for one sentence; see `samples/comparison/README.md`.

Verify after download:

```bash
sha256sum F5TTS_ctd_15ep_fp16.safetensors   # dbd46ec2…
sha256sum F5TTS_v1_Base_model_1250000.safetensors  # 670900fd…
```

Run either through `inference/tts_run.py` (`-p <file>`); the wrapper is required because
torchcodec in these images cannot decode the reference audio.
