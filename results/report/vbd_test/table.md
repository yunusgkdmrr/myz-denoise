## VoiceBank-DEMAND test (824): main comparison

### PESQ-WB  (n = 824 utterances)

| system | mean [95% CI] | Δ vs noisy [95% CI] | vs wiener: Δ, p (Holm) |
|---|---|---|---|
| noisy | 1.971 [1.920, 2.022] | — | — |
| wiener | 2.264 [2.213, 2.315] | +0.294 [+0.272, +0.315] | — |
| dtln_pretrained | 2.404 [2.367, 2.440] | +0.433 [+0.408, +0.460] | +0.139, p=<0.001 |

### STOI  (n = 824 utterances)

| system | mean [95% CI] | Δ vs noisy [95% CI] | vs wiener: Δ, p (Holm) |
|---|---|---|---|
| noisy | 0.921 [0.916, 0.925] | — | — |
| wiener | 0.915 [0.910, 0.920] | -0.006 [-0.007, -0.005] | — |
| dtln_pretrained | 0.919 [0.914, 0.923] | -0.002 [-0.004, -0.001] | +0.004, p=<0.001 |

### ESTOI  (n = 824 utterances)

| system | mean [95% CI] | Δ vs noisy [95% CI] | vs wiener: Δ, p (Holm) |
|---|---|---|---|
| noisy | 0.787 [0.776, 0.796] | — | — |
| wiener | 0.792 [0.782, 0.801] | +0.005 [+0.004, +0.006] | — |
| dtln_pretrained | 0.821 [0.813, 0.828] | +0.034 [+0.031, +0.038] | +0.029, p=<0.001 |

### SI-SDR (dB)  (n = 824 utterances)

| system | mean [95% CI] | Δ vs noisy [95% CI] | vs wiener: Δ, p (Holm) |
|---|---|---|---|
| noisy | 8.446 [8.089, 8.831] | — | — |
| wiener | 12.266 [11.898, 12.631] | +3.821 [+3.640, +3.987] | — |
| dtln_pretrained | 18.212 [17.952, 18.477] | +9.766 [+9.454, +10.065] | +5.946, p=<0.001 |
