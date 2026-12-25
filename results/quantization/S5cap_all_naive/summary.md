# INT8 dynamic quantization of `models/S5cap` (scheme `all`)

193 VoiceBank-DEMAND test pairs (48 kHz originals, soxr to 16 kHz). Single-threaded ONNX Runtime on the cloud workspace CPU.

| | FP32 | INT8 | Δ (INT8 − FP32) |
|---|---|---|---|
| size (both ONNX files) | 3877 kB | 1005 kB | -74% |
| time per 8 ms frame (mean) | 0.397 ms | 0.183 ms | -54% |
| time per frame (p99) | 0.667 ms | 0.447 ms | |
| PESQ (noisy 1.936) | 2.499 | 2.414 | -0.0850 [-0.0967, -0.0744] |
| STOI (noisy 0.928) | 0.931 | 0.931 | -0.0003 [-0.0005, -0.0001] |
| ESTOI (noisy 0.798) | 0.836 | 0.835 | -0.0012 [-0.0018, -0.0007] |
| SISDR (noisy 8.259) | 18.448 | 18.308 | -0.1400 [-0.1642, -0.1185] |

Median SNR of the INT8 output against the FP32 output: 34.6 dB.
