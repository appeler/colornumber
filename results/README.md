# Florida surname predictions

Each of the 43,781 test surnames counts once. Mean absolute error (MAE) is in percentage points. Mean squared error (MSE) uses shares between zero and one and gives more weight to large misses. Both average over all five groups. Modal accuracy uses the 43,263 surnames with a unique largest group.

| Model            |   MAE (points) |    MSE |   Modal accuracy (%) |
|:-----------------|---------------:|-------:|---------------------:|
| Training mean    |          14.53 | 0.0576 |                77.07 |
| MLP, shares      |           9.44 | 0.0329 |                85.20 |
| MLP, modal group |           8.90 | 0.0367 |                84.41 |
| LSTM             |           9.01 | 0.0310 |                85.98 |
| Transformer      |           9.63 | 0.0329 |                85.12 |

## Mean share across test surnames (%)

Each row averages the five shares over the same surnames. A model can be close on average and still make large errors for individual names. NH means non-Hispanic.

|                  |   Asian |   Hispanic |   NH Black |   NH White |   Other |
|:-----------------|--------:|-----------:|-----------:|-----------:|--------:|
| Observed         |    3.11 |      14.34 |       6.66 |      72.61 |    3.28 |
| MLP, shares      |    3.10 |      15.64 |       7.08 |      70.55 |    3.62 |
| MLP, modal group |    3.16 |      14.57 |       7.18 |      74.30 |    0.79 |
| LSTM             |    2.92 |      14.38 |       6.35 |      73.19 |    3.16 |
| Transformer      |    3.70 |      14.17 |       7.10 |      71.63 |    3.39 |

[Errors by group](scores.csv) · [Study design](../README.md)
