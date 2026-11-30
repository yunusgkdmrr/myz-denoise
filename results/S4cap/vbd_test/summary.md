## Mean metrics

| sys   |   pesq |   stoi |   estoi |   sisdr |
|:------|-------:|-------:|--------:|--------:|
| S4cap |  2.314 |  0.922 |   0.821 |  13.847 |
| noisy |  1.971 |  0.921 |   0.787 |   8.446 |

## S4cap: improvement over noisy by input-SNR bin

| bin   |   dPESQ |   dSTOI |   dSISDR |   n |
|:------|--------:|--------:|---------:|----:|
| <0    |   0.264 |   0.013 |    7.387 |  16 |
| 0-5   |   0.319 |   0.006 |    6.839 | 202 |
| 5-10  |   0.411 |   0.003 |    6.318 | 209 |
| 10-15 |   0.338 |  -0.002 |    4.973 | 206 |
| >15   |   0.305 |  -0.003 |    3.174 | 191 |

files with negative dSI-SDR: 0 / 824

## Clean-through (identity would be PESQ 4.64, STOI 1.0)

| sys   |   pesq |   stoi |   sisdr |
|:------|-------:|-------:|--------:|
| S4cap |  4.589 |  0.999 |  46.839 |
