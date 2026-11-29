# results/

Small, versioned result files only (summary.md, rows.csv, latency.json, plots).
Written by the Colab notebooks and committed back to GitHub.
Audio, checkpoints and datasets live on Google Drive (`MyDrive/myz-denoise/`).

| Folder | Produced by | Content |
|---|---|---|
| `baselines/vbd_test/` | notebooks/01 | S0 noisy, S1 Wiener, S2 pretrained DTLN on the full VB-DEMAND test set (824 utt.) + clean-through test |
| `baselines/ood/` | notebooks/01 | same systems on the unseen-noise set (DNS-5 test noises, -5..20 dB) |
