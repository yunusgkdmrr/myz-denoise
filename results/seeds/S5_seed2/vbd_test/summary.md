## Mean metrics

| sys      |   pesq |   stoi |   estoi |   sisdr |
|:---------|-------:|-------:|--------:|--------:|
| S5_seed2 |  2.343 |  0.926 |   0.816 |  17.77  |
| noisy    |  1.971 |  0.921 |   0.787 |   8.446 |

## S5_seed2: improvement over noisy by input-SNR bin

| bin   |   dPESQ |   dSTOI |   dSISDR |   n |
|:------|--------:|--------:|---------:|----:|
| <0    |   0.494 |   0.02  |   14.261 |  16 |
| 0-5   |   0.441 |   0.013 |   12.321 | 202 |
| 5-10  |   0.488 |   0.008 |   10.801 | 209 |
| 10-15 |   0.346 |   0.001 |    8.281 | 206 |
| >15   |   0.193 |  -0.002 |    5.251 | 191 |

files with negative dSI-SDR: 1 / 824

## Clean-through (identity would be PESQ 4.64, STOI 1.0)

| sys      |   pesq |   stoi |   sisdr |
|:---------|-------:|-------:|--------:|
| S5_seed2 |  4.203 |  0.993 |  34.312 |
