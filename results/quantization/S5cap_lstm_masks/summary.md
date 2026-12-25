# INT8 dynamic quantization of `models/S5cap` (scheme `lstm_masks`)

193 VoiceBank-DEMAND test pairs (48 kHz originals, soxr to 16 kHz). Single-threaded ONNX Runtime on the cloud workspace CPU.

| | FP32 | INT8 | Δ (INT8 − FP32) |
|---|---|---|---|
| size (both ONNX files) | 3877 kB | 1794 kB | -54% |
| time per 8 ms frame (mean) | 0.346 ms | 0.246 ms | -29% |
| time per frame (p99) | 0.584 ms | 0.487 ms | |
| PESQ (noisy 1.936) | 2.499 | 2.493 | -0.0060 [-0.0071, -0.0049] |
| STOI (noisy 0.928) | 0.931 | 0.931 | -0.0000 [-0.0001, +0.0000] |
| ESTOI (noisy 0.798) | 0.836 | 0.836 | -0.0000 [-0.0001, +0.0001] |
| SISDR (noisy 8.259) | 18.448 | 18.410 | -0.0373 [-0.0457, -0.0290] |

Median SNR of the INT8 output against the FP32 output: 39.2 dB.
