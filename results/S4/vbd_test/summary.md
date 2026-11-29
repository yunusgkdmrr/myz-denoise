## Mean metrics

| sys   |   pesq |   stoi |   estoi |   sisdr |
|:------|-------:|-------:|--------:|--------:|
| S4    |  2.21  |  0.922 |   0.814 |  13.532 |
| noisy |  1.971 |  0.921 |   0.787 |   8.446 |

## S4: improvement over noisy by input-SNR bin

| bin   |   dPESQ |   dSTOI |   dSISDR |   n |
|:------|--------:|--------:|---------:|----:|
| <0    |   0.257 |   0.004 |    6.45  |  16 |
| 0-5   |   0.213 |   0.005 |    6.495 | 202 |
| 5-10  |   0.306 |   0     |    6.165 | 209 |
| 10-15 |   0.239 |  -0.001 |    4.643 | 206 |
| >15   |   0.191 |  -0.002 |    2.782 | 191 |

files with negative dSI-SDR: 0 / 824

## Clean-through (identity would be PESQ 4.64, STOI 1.0)

| sys   |   pesq |   stoi |   sisdr |
|:------|-------:|-------:|--------:|
| S4    |  4.541 |  0.999 |  41.267 |
