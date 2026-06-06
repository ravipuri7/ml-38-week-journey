# ML OOS / OOF Report

- Symbols: 3
- Base training events: 139
- Research OOF performed: True (GroupKFold by symbol)

## OOF fold AUC/AP (held-out folds only)
| target        |    AUC |     AP |
|:--------------|-------:|-------:|
| monster_label | 0.5121 | 0.4056 |
| real_label    | 0.5032 | 0.4855 |
| tiny_label    | 0.5228 | 0.3738 |

## OOF bucket quality
| bucket          |   N |   tiny_rate |   real_rate |   monster_rate |   median_offered |   mean_offered |   avg_R_flat |
|:----------------|----:|------------:|------------:|---------------:|-----------------:|---------------:|-------------:|
| Monster FE high |   1 |      0      |      0      |         0      |           0.0324 |         0.0324 |       0.1748 |
| Normal/base     |  76 |      0.3158 |      0.4474 |         0.2632 |           0.0394 |         0.0684 |       1.2215 |
| Real FE high    |  13 |      0.2308 |      0.6154 |         0.4615 |           0.0976 |         0.1062 |       2.1765 |
| Tiny risk high  |  49 |      0.3061 |      0.4082 |         0.2245 |           0.0378 |         0.0698 |       2.1249 |

Buckets are expected to monotonically increase median offered MFE from Tiny risk high -> Normal/base -> Real FE high -> Monster FE high. If they do not on this slice, treat sizing alpha as unproven and widen the universe.