## Mean metrics

| sys         |   pesq |   stoi |   estoi |   sisdr |
|:------------|-------:|-------:|--------:|--------:|
| S5cap_seed1 |  2.479 |  0.924 |   0.823 |  18.22  |
| noisy       |  1.971 |  0.921 |   0.787 |   8.446 |

## S5cap_seed1: improvement over noisy by input-SNR bin

| bin   |   dPESQ |   dSTOI |   dSISDR |   n |
|:------|--------:|--------:|---------:|----:|
| <0    |   0.624 |   0.018 |   16.483 |  16 |
| 0-5   |   0.552 |   0.012 |   13.175 | 202 |
| 5-10  |   0.617 |   0.003 |   11.151 | 209 |
| 10-15 |   0.492 |  -0.002 |    8.613 | 206 |
| >15   |   0.35  |  -0.005 |    5.361 | 191 |

files with negative dSI-SDR: 1 / 824

## Clean-through (identity would be PESQ 4.64, STOI 1.0)

| sys         |   pesq |   stoi |   sisdr |
|:------------|-------:|-------:|--------:|
| S5cap_seed1 |    4.3 |  0.986 |  32.536 |
