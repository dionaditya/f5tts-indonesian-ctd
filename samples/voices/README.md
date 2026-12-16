# Changing the speaker (no retraining)

Same text, same settings, same checkpoint — only the reference clip differs:

| file | reference | ASR round-trip |
|---|---|---|
| `voice_a.wav` | `ref_voice_a.wav` — male podcast speaker | 0.71 |
| `voice_b.wav` | `ref_voice_b.wav` — a different podcast speaker | 0.57 |

Both generated on the VPS CPU (`--nfe_step 16`, ~4 min each for ~6 s of audio).

Note: `ref_voice_a.wav` is byte-identical to the reference behind `samples/sample_1_formal.wav`
and `samples/sample_3_announcement.wav` — the best-of-N picker selected the same candidate
clip for both, so those two GPU samples share one voice. Only two distinct reference
clips survived locally; the rest of the corpus is on the GPU box (currently unstartable —
SaladCloud account is out of credits).

To add any other voice, see `INFERENCE.md` → "Changing the speaker": drop
`refs/<name>.wav` (3–12 s, clean, single speaker) + `refs/<name>.txt` (its exact words)
and pass them to `tts.sh`.
