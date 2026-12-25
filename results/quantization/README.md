# INT8 quantization of S5cap

`scripts/quantize.py` (ONNX Runtime dynamic quantization: int8 weights, activations
quantized on the fly). 193 VoiceBank-DEMAND test pairs, 48 kHz originals resampled to
16 kHz with soxr. Five schemes were first screened on 24 files; the two below were run on all 193.

| scheme | size | time / 8 ms frame | ΔPESQ [95% CI] | ΔSI-SDR | ΔESTOI |
|---|---|---|---|---|---|
| FP32 (reference) | 3877 kB | 0.35–0.40 ms | — (2.499) | — (18.45 dB) | — (0.836) |
| **`lstm_masks`** (LSTMs + mask layers int8; learned encoder/decoder FP32) | **1794 kB (−54%)** | **−29%** | **−0.006 [−0.007, −0.005]** | −0.04 dB | 0.000 |
| `all` (every LSTM and MatMul int8) | 1005 kB (−74%) | −54% | −0.085 [−0.097, −0.074] | −0.14 dB | −0.001 |

Screening on 24 files: `all_perchannel` −0.060 PESQ, `matmul_only` −0.060, `lstm_only` −0.006,
`stage2_only` −0.092. The LSTMs (most of the weights) quantize almost for free; the
quality loss comes from the stage-2 learned encoder and decoder, which act directly on
the waveform. Keeping just those two small matrices (≈260k weights) in FP32 gives half
the size with no measurable loss in intelligibility and a PESQ change 13x smaller than
the gap between S5cap and the pretrained model.

Timing is single-threaded on a shared cloud CPU and varies by ±15% between runs; compare
within a row. The chosen model is in `models/S5cap_int8/`.
Details: [`S5cap_lstm_masks/summary.md`](S5cap_lstm_masks/summary.md), [`S5cap_all_naive/summary.md`](S5cap_all_naive/summary.md).
