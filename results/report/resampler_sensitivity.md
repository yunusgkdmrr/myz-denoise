# Sensitivity to the 48→16 kHz resampler

Found while checking the exported ONNX models against the stored per-file scores (25 Dec 2026).

The VoiceBank-DEMAND copy we trained and tested on (Hugging Face mirror, already 16 kHz) was resampled with a sharp,
soxr-style filter. Re-running the exported models on the original 48 kHz files resampled two ways:

| System | PESQ (soxr HQ) | PESQ (scipy polyphase) | Δ | SI-SDR soxr | SI-SDR poly |
|---|---|---|---|---|---|
| pretrained | 2.411 | 2.399 | -0.012 | 18.45 | 18.36 |
| S3 | 2.327 | 2.247 | -0.080 | 16.69 | 16.41 |
| S5 | 2.383 | 2.307 | -0.076 | 18.42 | 18.16 |
| S5cap | 2.473 | 2.379 | -0.094 | 18.58 | 18.13 |

49 VB test files (every 4th of the 193 local 48 kHz pairs). With the soxr resampler the exported S5cap model
reproduces the stored Colab scores (12 files: mean |ΔPESQ| 0.015, max 0.05), so the export is correct.

**Reading.** Our models (trained only on audio from one resampler) lose ≈0.08–0.09 PESQ when the 7–8 kHz band edge
looks different; the pretrained DTLN (trained on native-16 kHz DNS data) moves by only 0.01. Under the polyphase
resampler S5cap's lead over the pretrained model disappears (2.379 vs 2.399). The headline comparison therefore holds
for matched preprocessing only; this is a training-data diversity effect, not a bug in evaluation.

**Fix to test (S6):** S5cap + random band-edge augmentation (random resampler / low-pass 6.5–8 kHz on the noisy input).
**Demo:** the browser demo clips are resampled with soxr HQ; uploads use the browser's own resampler.
