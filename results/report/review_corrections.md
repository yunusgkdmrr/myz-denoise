# Independent review: findings and what was done

An independent agent reviewed the repository without having seen how it was built. It
recomputed every number in `results/report/` from `rows.csv`, re-ran the baselines on
real VoiceBank pairs, and checked the metric code, the alignment, the data splits and
the statistics. This file records what it found and what changed. Commit messages
written before the review are not edited; where they disagree with this file, this
file is correct.

## Confirmed correct

- **Metrics.** PESQ-WB, STOI/ESTOI and SI-SDR use the right argument order and 16 kHz.
- **Streaming alignment.** Cross-correlation lag is 0.
- **Inputs.** All systems receive identical inputs, and no system sees the clean signal.
- **Splits.** Validation is speaker-disjoint, and test speakers are not in training.
- **Model selection.** Checkpoints are chosen on validation loss only.
- **Statistics code.** Bootstrap, Wilcoxon and Holm are implemented correctly on paired data.
- **Reproducibility.** Every table value reproduces from `rows.csv`.
- **Tests.** 16/16 pass.

## Findings and actions

| # | Finding | Severity | Action |
|---|---|---|---|
| 1 | DNS noise was split by file, not by source recording. Segments of one recording are in both training and the "unseen" set (at least 63% of pairs affected). | important | The split is now by recording. `ood-disjoint` lists the clean subset, and `analyze.py --only-files` reports on it. The review's own check on the disjoint pairs: S5cap − pretrained ΔPESQ +0.135, ΔSI-SDR +0.45 dB (conclusions hold). |
| 2 | The "Δ vs Wiener, p" column paired a **mean** difference with a Wilcoxon (median) p-value. In 8 cells they point in opposite directions (e.g. S4cap: mean −0.005, median +0.016, better on 61% of files). | important | The column now shows mean Δ / median Δ / share of files better, plus a note on how to read p. |
| 3 | `error_analysis.md` said STOI drops are concentrated at low SNR. It is the opposite: the STOI gain is largest at low SNR, and drops are flat or more frequent at high SNR. | important | Section rewritten. |
| 4 | Stale or false statements in `error_analysis.md` and commit 967470c: "14 files" (correct: 11), "door clips are the only losses" (door 5, fan 3, munching 2, squeak 1), "door slams are the hardest", "matches or beats the pretrained model in every category" (true only for SI-SDR; fan is lower in ΔPESQ and ΔSTOI). | important | Corrected, and the category table now shows all categories and metrics. |
| 5 | One training seed per variant. S4cap/S5cap were designed after seeing S4's test results. | important | Stated as a limitation. The capped-loss decision is also supported on the **validation** set alone: S4 → S4cap val PESQ 1.915 → 1.979, val SI-SDR 14.56 → 14.89; S5 → S5cap val PESQ 1.960 → 2.029, val SI-SDR 14.26 → 14.79. Extra seeds remain open (see below). |
| 6a | "Equal STOI (p = 0.12)" overstates. Not significant is not the same as equal. | minor | Reworded. |
| 6b | Unseen-noise pairs are clustered (200 utterances × up to 6 SNRs). | minor | Unseen-noise CIs now resample whole utterances. |
| 6c | Latencies were measured in different Colab sessions. | minor | Real-time claim (RTF ≈ 0.06) kept. Cross-system latency differences are not claimed. |
| 6d | `pesq_wb` silently returns NaN. Duplicate system labels are dropped silently. | minor | Duplicates now warn. No NaNs in current results. |
| 6e | Both validation speakers are male. VB test has only 2 speakers. | minor | Stated as a limitation. |

## Recording-disjoint check (done 25 Dec 2026)

336 of the 1187 unseen-noise pairs use a noise recording with no segment in training
([tables](ood_disjoint/table.md), [vs pretrained](ood_disjoint_vs_pretrained/table.md)).
On this subset S5cap vs the pretrained DTLN: PESQ +0.154 mean / +0.112 median, better on
67% of files (p < 0.001); SI-SDR +0.57 dB mean / +0.39 dB median, 60% (p < 0.001);
STOI +0.002 (p = 0.08) and ESTOI +0.001 (p = 0.24), i.e. no difference in intelligibility.
The PESQ and SI-SDR advantage is as large as on the full set (full set: +0.124 PESQ), so the
leak did not create it. S5 without the capped loss is level with the pretrained model on
PESQ (+0.003 median, p = 0.13) and slightly lower on ESTOI.

## Open

- **Seed variance (optional, about 2.5 h of L4).** Retrain S5 and S5cap with 2 more
  seeds each to show that the capped-loss gain exceeds run-to-run variation.
