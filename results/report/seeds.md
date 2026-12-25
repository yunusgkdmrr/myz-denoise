# Seed variance: S5 and S5cap

Seed 42 is the main run of each variant; seeds 1 and 2 were trained with identical settings in `notebooks/03_finalize.ipynb`.

## VoiceBank-DEMAND test (824)

| Variant | PESQ-WB seeds 42 / 1 / 2 | SI-SDR (dB) seeds 42 / 1 / 2 | STOI seeds 42 / 1 / 2 | PESQ-WB mean ± sd | SI-SDR (dB) mean ± sd | STOI mean ± sd |
|---|---|---|---|---|---|---|
| S5 | 2.398 / 2.438 / 2.343 | 18.04 / 18.32 / 17.77 | 0.9246 / 0.9258 / 0.9264 | 2.393 ± 0.047 | 18.05 ± 0.28 | 0.9256 ± 0.0009 |
| S5cap | 2.482 / pending / pending | 18.20 / pending / pending | 0.9249 / pending / pending | — | — | — |

## Unseen DNS noise (1,187 valid)

| Variant | PESQ-WB seeds 42 / 1 / 2 | SI-SDR (dB) seeds 42 / 1 / 2 | STOI seeds 42 / 1 / 2 | PESQ-WB mean ± sd | SI-SDR (dB) mean ± sd | STOI mean ± sd |
|---|---|---|---|---|---|---|
| S5 | 2.105 / 2.141 / 2.029 | 16.19 / 16.45 / 15.92 | 0.8880 / 0.8942 / 0.8889 | 2.092 ± 0.057 | 16.19 ± 0.27 | 0.8904 ± 0.0033 |
| S5cap | 2.222 / pending / pending | 16.60 / pending / pending | 0.8958 / pending / pending | — | — | — |

## Is the capped-loss gain larger than seed noise?

- VoiceBank-DEMAND test (824): pending (3/3 S5 runs, 1/3 S5cap runs).
- Unseen DNS noise (1,187 valid): pending (3/3 S5 runs, 1/3 S5cap runs).
