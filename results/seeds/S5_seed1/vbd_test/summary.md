## Mean metrics

| sys      |   pesq |   stoi |   estoi |   sisdr |
|:---------|-------:|-------:|--------:|--------:|
| S5_seed1 |  2.438 |  0.926 |   0.822 |  18.325 |
| noisy    |  1.971 |  0.921 |   0.787 |   8.446 |

## S5_seed1: improvement over noisy by input-SNR bin

| bin   |   dPESQ |   dSTOI |   dSISDR |   n |
|:------|--------:|--------:|---------:|----:|
| <0    |   0.65  |   0.019 |   15.826 |  16 |
| 0-5   |   0.545 |   0.014 |   13.257 | 202 |
| 5-10  |   0.581 |   0.007 |   11.329 | 209 |
| 10-15 |   0.441 |   0     |    8.608 | 206 |
| >15   |   0.274 |  -0.003 |    5.593 | 191 |

files with negative dSI-SDR: 1 / 824

## Clean-through (identity would be PESQ 4.64, STOI 1.0)

| sys      |   pesq |   stoi |   sisdr |
|:---------|-------:|-------:|--------:|
| S5_seed1 |  4.305 |  0.992 |  31.975 |
