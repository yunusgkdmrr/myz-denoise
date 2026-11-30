## Mean metrics

| sys   |   pesq |   stoi |   estoi |   sisdr |
|:------|-------:|-------:|--------:|--------:|
| S5cap |  2.482 |  0.925 |   0.826 |  18.205 |
| noisy |  1.971 |  0.921 |   0.787 |   8.446 |

## S5cap: improvement over noisy by input-SNR bin

| bin   |   dPESQ |   dSTOI |   dSISDR |   n |
|:------|--------:|--------:|---------:|----:|
| <0    |   0.634 |   0.013 |   15.443 |  16 |
| 0-5   |   0.581 |   0.011 |   13.049 | 202 |
| 5-10  |   0.605 |   0.005 |   11.325 | 209 |
| 10-15 |   0.494 |   0     |    8.551 | 206 |
| >15   |   0.343 |  -0.002 |    5.394 | 191 |

files with negative dSI-SDR: 1 / 824

## Clean-through (identity would be PESQ 4.64, STOI 1.0)

| sys   |   pesq |   stoi |   sisdr |
|:------|-------:|-------:|--------:|
| S5cap |  4.336 |  0.993 |  32.464 |
