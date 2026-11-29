## Mean metrics

| sys             |   pesq |   stoi |   estoi |   sisdr |
|:----------------|-------:|-------:|--------:|--------:|
| dtln_pretrained |  2.404 |  0.919 |   0.821 |  18.212 |
| noisy           |  1.971 |  0.921 |   0.787 |   8.446 |
| wiener          |  2.264 |  0.915 |   0.792 |  12.266 |

## wiener: improvement over noisy by input-SNR bin

| bin   |   dPESQ |   dSTOI |   dSISDR |   n |
|:------|--------:|--------:|---------:|----:|
| <0    |   0.271 |  -0.007 |    6.331 |  16 |
| 0-5   |   0.271 |  -0.008 |    4.443 | 202 |
| 5-10  |   0.339 |  -0.007 |    4.169 | 209 |
| 10-15 |   0.307 |  -0.005 |    3.73  | 206 |
| >15   |   0.257 |  -0.005 |    2.67  | 191 |

files with negative dSI-SDR: 9 / 824

## dtln_pretrained: improvement over noisy by input-SNR bin

| bin   |   dPESQ |   dSTOI |   dSISDR |   n |
|:------|--------:|--------:|---------:|----:|
| <0    |   0.591 |  -0.001 |   16.763 |  16 |
| 0-5   |   0.502 |   0.01  |   13.635 | 202 |
| 5-10  |   0.526 |  -0.001 |   11.259 | 209 |
| 10-15 |   0.422 |  -0.009 |    8.264 | 206 |
| >15   |   0.257 |  -0.011 |    5.076 | 191 |

files with negative dSI-SDR: 5 / 824

## Clean-through (identity would be PESQ 4.64, STOI 1.0)

| sys             |   pesq |   stoi |   sisdr |
|:----------------|-------:|-------:|--------:|
| dtln_pretrained |  4.064 |  0.983 |  27.858 |
| wiener          |  4.078 |  0.993 |  26.072 |
