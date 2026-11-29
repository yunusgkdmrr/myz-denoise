## Mean metrics

| sys   |   pesq |   stoi |   estoi |   sisdr |
|:------|-------:|-------:|--------:|--------:|
| S3    |  2.354 |  0.921 |   0.822 |  16.713 |
| noisy |  1.971 |  0.921 |   0.787 |   8.446 |

## S3: improvement over noisy by input-SNR bin

| bin   |   dPESQ |   dSTOI |   dSISDR |   n |
|:------|--------:|--------:|---------:|----:|
| <0    |   0.41  |   0.008 |   11.2   |  16 |
| 0-5   |   0.386 |   0.007 |   10.768 | 202 |
| 5-10  |   0.452 |   0.002 |    9.315 | 209 |
| 10-15 |   0.374 |  -0.004 |    7.417 | 206 |
| >15   |   0.312 |  -0.004 |    5.15  | 191 |

files with negative dSI-SDR: 2 / 824

## Clean-through (identity would be PESQ 4.64, STOI 1.0)

| sys   |   pesq |   stoi |   sisdr |
|:------|-------:|-------:|--------:|
| S3    |  4.061 |   0.99 |  25.857 |
