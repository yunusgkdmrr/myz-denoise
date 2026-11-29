## Unseen DNS noise (1190): main comparison

### PESQ-WB  (n = 1190 utterances)

| system | mean [95% CI] | Δ vs noisy [95% CI] | vs wiener: Δ, p (Holm) |
|---|---|---|---|
| noisy | 1.554 [1.521, 1.589] | — | — |
| wiener | 1.687 [1.650, 1.724] | +0.132 [+0.115, +0.151] | — |
| dtln_pretrained | 2.103 [2.070, 2.137] | +0.549 [+0.529, +0.569] | +0.417, p=<0.001 |

### STOI  (n = 1190 utterances)

| system | mean [95% CI] | Δ vs noisy [95% CI] | vs wiener: Δ, p (Holm) |
|---|---|---|---|
| noisy | 0.859 [0.852, 0.865] | — | — |
| wiener | 0.854 [0.848, 0.860] | -0.004 [-0.005, -0.004] | — |
| dtln_pretrained | 0.895 [0.890, 0.899] | +0.036 [+0.033, +0.040] | +0.041, p=<0.001 |

### ESTOI  (n = 1190 utterances)

| system | mean [95% CI] | Δ vs noisy [95% CI] | vs wiener: Δ, p (Holm) |
|---|---|---|---|
| noisy | 0.700 [0.690, 0.711] | — | — |
| wiener | 0.709 [0.699, 0.718] | +0.008 [+0.006, +0.010] | — |
| dtln_pretrained | 0.776 [0.767, 0.784] | +0.075 [+0.071, +0.079] | +0.067, p=<0.001 |

### SI-SDR (dB)  (n = 1190 utterances)

| system | mean [95% CI] | Δ vs noisy [95% CI] | vs wiener: Δ, p (Holm) |
|---|---|---|---|
| noisy | 7.847 [7.272, 8.448] | — | — |
| wiener | 9.414 [8.932, 9.873] | +1.568 [+1.225, +1.843] | — |
| dtln_pretrained | 16.096 [15.777, 16.401] | +8.249 [+7.813, +8.643] | +6.682, p=<0.001 |
