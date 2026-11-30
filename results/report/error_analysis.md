# Error analysis (S5cap, best model)

Per-file view of where the best model gains little or loses, on the full
VB-DEMAND test set (824) and the unseen-noise set (1187 valid pairs).

## 1. A data issue found and fixed

Three unseen-noise pairs had a *measured* input SNR of 107–114 dB instead of
their 10/20 dB target: the random excerpt of the noise clip (a door recording)
was silent, so the pairs were effectively clean→clean. Their noisy-input SI-SDR
of ~110 dB inflated the noisy mean and showed up as fake "−80 dB" failures.

- `scripts/analyze.py --ood` now drops pairs whose measured SNR misses every
  mixing level by more than 1 dB (3 of 1190; all tables regenerated).
- `scripts/prepare_data.py ood` now rejects such excerpts when building the set.
- Conclusions are unchanged; e.g. noisy SI-SDR 7.85 → 7.58 dB.

## 2. Where S5cap struggles

**Noise type (unseen set, mean improvement over noisy input):**

| noise category | n | ΔSI-SDR S5cap | ΔSI-SDR pretrained DTLN | ΔSI-SDR S3 | ΔPESQ S5cap |
|---|---:|---:|---:|---:|---:|
| breath | 36 | 6.9 | 6.1 | 2.1 | 0.69 |
| fan | 223 | 8.0 | 8.0 | 4.2 | 0.70 |
| munching | 28 | 8.0 | 6.6 | 2.5 | 0.56 |
| squeak | 106 | 8.4 | 7.7 | 2.2 | 0.59 |
| door | 605 | 9.2 | 8.7 | 2.6 | 0.68 |
| typing | 170 | 10.6 | 9.6 | 2.3 | 0.72 |

- **Breathing** is the hardest: it is produced by the vocal tract, so it looks
  most like speech to a mask-based model.
- **Door slams** are impulsive; a few individual door clips are the only cases
  where S5cap lowers SI-SDR at all (14 of 1187 files).
- S3 (VB-DEMAND noise only) gains only 2–4 dB on every category: the
  generalisation gap is uniform, not tied to one noise type.
- S5cap is at least as good as the authors' model in every category.

**Intelligibility at low SNR:** S5cap raises PESQ and SI-SDR almost everywhere
(SI-SDR worse than input in 1/824 VB files), but lowers STOI by more than 0.01
in 139/824 VB files. These are concentrated at low input SNR (Spearman ρ between
input SNR and ΔSTOI: −0.23 on VB, −0.50 on unseen noise): when speech and noise
overlap heavily, the mask also attenuates weak consonants. This is the known
quality-vs-intelligibility trade-off of mask-based enhancement and the reason
STOI/ESTOI are reported next to PESQ.

**Versus the pretrained DTLN, file by file:** S5cap has the higher PESQ on 67%
of VB-DEMAND files and 64% of unseen-noise files.

## 3. Caveat on the comparison with the pretrained DTLN

Both test sets are closer to our training data than to the authors': VB-DEMAND
test shares recording conditions with VB-DEMAND train, and the unseen DNS noises
come from the same DNS-5 archive as our training noises (disjoint files). The
fair statement is "on par with or better than the authors' 500 h model on these
two test sets, with ~50× less speech data", not "better in general".
