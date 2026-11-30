### Clean speech in → out (identity = PESQ 4.64, STOI 1.0)

Lower values mean the system distorts speech even when there is no noise.

| sys             |   pesq |   stoi |   estoi |   sisdr |
|:----------------|-------:|-------:|--------:|--------:|
| wiener          |  4.078 |  0.993 |   0.973 |  26.072 |
| dtln_pretrained |  4.064 |  0.983 |   0.955 |  27.858 |
| S3              |  4.061 |  0.99  |   0.965 |  25.857 |
| S4              |  4.541 |  0.999 |   0.997 |  41.267 |
| S4cap           |  4.589 |  0.999 |   0.997 |  46.839 |
| S5              |  4.305 |  0.993 |   0.978 |  33.387 |
| S5cap           |  4.336 |  0.993 |   0.979 |  32.464 |
