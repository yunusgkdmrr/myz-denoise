# Error analysis (S5cap, best model)

Per-file view of where the best model gains little or loses, on the full
VB-DEMAND test set (824 files) and the unseen-noise set (1187 valid pairs).
Revised after an independent review (see `review_corrections.md`).

## 1. Two data issues found and fixed

**Silent noise excerpts.** Three unseen-noise pairs had a measured input SNR of
107–114 dB instead of their 10/20 dB target: the random excerpt of the noise
clip was silent, so the pairs were effectively clean→clean.
- `analyze.py --ood` drops pairs that miss every mixing level by more than 1 dB (3 of 1190).
- `prepare_data.py ood` now rejects such excerpts.
- Conclusions are unchanged; for example, the noisy input's SI-SDR moves from 7.85 to 7.58 dB.

**Noise recordings shared between training and the "unseen" set.** DNS-5 noise
files are numbered segments of one Freesound recording
(`door_…_264889_0 … _19`). The train/test split hashed *file names*, so
segments of the same recording ended up on both sides.
- The review estimates that at least 63% of the unseen-noise pairs use a noise
  recording that S5/S5cap also heard in training (another segment of it).
- The split is now by recording (`recording_id()` in `prepare_data.py`).
- For the existing results, `prepare_data.py ood-disjoint` lists the pairs whose
  noise recording never appears in training. `analyze.py --only-files` reports
  on that subset.
- On the provably disjoint pairs the review found the same picture:
  S5cap − pretrained ΔPESQ +0.135, ΔSI-SDR +0.45 dB. So the effect is small, but
  "unseen noise" should be read as "unseen noise files" until the disjoint table
  is in.

## 2. Where S5cap struggles

**By noise type** (unseen set, mean improvement over the noisy input; small
categories have wide uncertainty and no CI is given):

| noise category | n | ΔSI-SDR S5cap | ΔSI-SDR pretrained | ΔPESQ S5cap | ΔPESQ pretrained | ΔSTOI S5cap | ΔSTOI pretrained |
|---|---:|---:|---:|---:|---:|---:|---:|
| breath | 36 | 6.9 | 6.1 | 0.69 | 0.55 | 0.029 | 0.025 |
| copy-machine | 5 | 7.2 | 6.1 | 0.68 | 0.39 | 0.030 | 0.033 |
| fan | 223 | 8.0 | 8.0 | 0.70 | 0.71 | 0.016 | 0.023 |
| munching | 28 | 8.0 | 6.6 | 0.56 | 0.30 | 0.041 | 0.027 |
| dragging | 10 | 8.3 | 6.9 | 0.59 | 0.50 | 0.020 | 0.029 |
| squeak | 106 | 8.4 | 7.7 | 0.59 | 0.47 | 0.043 | 0.039 |
| door | 605 | 9.2 | 8.7 | 0.68 | 0.53 | 0.034 | 0.032 |
| mislabeled | 4 | 10.3 | 9.6 | 0.43 | 0.30 | 0.122 | 0.089 |
| typing | 170 | 10.6 | 9.6 | 0.72 | 0.52 | 0.076 | 0.071 |

- **Breathing** gives the smallest SI-SDR gain. It comes from the vocal tract,
  so it resembles speech most.
- **Fan** (stationary) is the one large category where S5cap is not ahead:
  equal in SI-SDR, slightly lower in ΔPESQ and ΔSTOI than the pretrained DTLN.
  S5cap is also lower in ΔSTOI on dragging and copy-machine (n ≤ 10).
- S5cap lowers SI-SDR on 11 of 1187 pairs: door 5, fan 3, munching 2, squeak 1.

**Intelligibility (STOI).** S5cap raises PESQ and SI-SDR almost everywhere
(SI-SDR below the input on 1/824 VB files). It lowers STOI by more than 0.01 on
139/824 VB files and 122/1187 unseen-noise pairs. These drops are **not**
concentrated at low SNR:
- The STOI *gain* is largest at low SNR. On the unseen set it is +0.076 at
  −5 dB and +0.006 at +20 dB.
- The number of files with a drop is flat or rises with SNR:
  - VB, per bin: 3/16, 28/202, 36/209, 37/206, 35/191.
  - Unseen set, −5 … +20 dB: 19, 16, 11, 23, 27, 26.

So the model mostly costs a little intelligibility where there was little noise
to remove: mild speech distortion on already clean-ish input. This matches the
clean-input test (STOI 0.993 instead of 1.0).

**Versus the pretrained DTLN, file by file:** S5cap has the higher PESQ on 67%
of VB-DEMAND files and 64% of unseen-noise pairs.

## 3. Caveats on the comparison with the pretrained DTLN

- **Home advantage.** Both test sets are closer to our training data than to the
  authors'. VB-DEMAND test shares recording conditions with VB-DEMAND train. The
  unseen DNS noises come from the same DNS-5 archive as our training noise (see §1).
  The pretrained model's DNS-2020 noise also came from Freesound/AudioSet, so the
  set may not be fully unseen for it either.
- **Where it is clearly ahead.** S5cap is clearly ahead on PESQ.
  - SI-SDR: on par on VB-DEMAND (−0.01 dB mean, +0.25 dB median); slightly ahead
    on unseen noise.
  - STOI on unseen noise: no significant difference (p = 0.12). That is not the
    same as "equal". ESTOI is slightly lower (−0.002).
- **The fair statement** is: on par with or better than the authors' 500 h
  model on these two test sets, with about 50× less speech data.
