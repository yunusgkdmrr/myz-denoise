## Mean metrics

| sys         |   pesq |   stoi |   estoi |   sisdr |
|:------------|-------:|-------:|--------:|--------:|
| S5cap_seed2 |  2.451 |  0.927 |   0.822 |  18.148 |
| noisy       |  1.971 |  0.921 |   0.787 |   8.446 |

## S5cap_seed2: improvement over noisy by input-SNR bin

| bin   |   dPESQ |   dSTOI |   dSISDR |   n |
|:------|--------:|--------:|---------:|----:|
| <0    |   0.577 |   0.019 |   15.24  |  16 |
| 0-5   |   0.536 |   0.015 |   12.98  | 202 |
| 5-10  |   0.585 |   0.007 |   11.228 | 209 |
| 10-15 |   0.466 |   0.001 |    8.522 | 206 |
| >15   |   0.313 |  -0.003 |    5.375 | 191 |

files with negative dSI-SDR: 1 / 824

## Clean-through (identity would be PESQ 4.64, STOI 1.0)

| sys         |   pesq |   stoi |   sisdr |
|:------------|-------:|-------:|--------:|
| S5cap_seed2 |  4.289 |  0.991 |  32.417 |
