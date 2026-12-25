# Seed variance: S5 and S5cap

Seed 42 is the main run of each variant; seeds 1 and 2 were trained with identical settings in `notebooks/03_finalize.ipynb`.

## VoiceBank-DEMAND test (824)

| Variant | PESQ-WB seeds 42 / 1 / 2 | SI-SDR (dB) seeds 42 / 1 / 2 | STOI seeds 42 / 1 / 2 | PESQ-WB mean ± sd | SI-SDR (dB) mean ± sd | STOI mean ± sd |
|---|---|---|---|---|---|---|
| S5 | 2.398 / 2.438 / 2.343 | 18.04 / 18.32 / 17.77 | 0.9246 / 0.9258 / 0.9264 | 2.393 ± 0.047 | 18.05 ± 0.28 | 0.9256 ± 0.0009 |
| S5cap | 2.482 / 2.479 / 2.451 | 18.20 / 18.22 / 18.15 | 0.9249 / 0.9235 / 0.9266 | 2.470 ± 0.017 | 18.19 ± 0.04 | 0.9250 ± 0.0015 |

## Unseen DNS noise (1,187 valid)

| Variant | PESQ-WB seeds 42 / 1 / 2 | SI-SDR (dB) seeds 42 / 1 / 2 | STOI seeds 42 / 1 / 2 | PESQ-WB mean ± sd | SI-SDR (dB) mean ± sd | STOI mean ± sd |
|---|---|---|---|---|---|---|
| S5 | 2.105 / 2.141 / 2.029 | 16.19 / 16.45 / 15.92 | 0.8880 / 0.8942 / 0.8889 | 2.092 ± 0.057 | 16.19 ± 0.27 | 0.8904 ± 0.0033 |
| S5cap | 2.222 / 2.177 / 2.132 | 16.60 / 16.68 / 16.39 | 0.8958 / 0.8930 / 0.8927 | 2.177 ± 0.045 | 16.56 ± 0.15 | 0.8938 ± 0.0017 |

## Is the capped-loss gain larger than seed noise?

- VoiceBank-DEMAND test (824): S5cap − S5 = +0.077 PESQ; pooled seed sd 0.036 (2.2 sd). Every S5cap seed above every S5 seed: yes.
- Unseen DNS noise (1,187 valid): S5cap − S5 = +0.085 PESQ; pooled seed sd 0.051 (1.7 sd). Every S5cap seed above every S5 seed: no.

## S5cap seeds against the pretrained DTLN

- VoiceBank-DEMAND test (824): pretrained 2.404; S5cap 2.470 (lowest seed 2.451), gap +0.067; every S5cap seed above it: yes.
- Unseen DNS noise (1,187 valid): pretrained 2.098; S5cap 2.177 (lowest seed 2.132), gap +0.079; every S5cap seed above it: yes.
