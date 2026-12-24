Square brackets are 95% confidence intervals from resampling customers. New items had fewer than 5 purchases before the test week.

| Retrieval, final week | Recall@100 | Recall@500 | New items recall@100 | New items recall@500 |
| --- | --- | --- | --- | --- |
| Full model | 0.1786 [0.1763, 0.1808] | 0.4074 [0.4046, 0.4100] | 0.0055 [0.0040, 0.0070] | 0.0390 [0.0351, 0.0432] |
| Without images | 0.1731 [0.1711, 0.1754] | 0.3984 [0.3955, 0.4011] | 0.0015 [0.0008, 0.0023] | 0.0231 [0.0199, 0.0262] |
| Without text | 0.1773 [0.1751, 0.1795] | 0.4014 [0.3986, 0.4042] | 0.0026 [0.0017, 0.0037] | 0.0371 [0.0332, 0.0409] |
| Without catalogue fields | 0.1572 [0.1549, 0.1592] | 0.3756 [0.3727, 0.3784] | 0.0017 [0.0009, 0.0026] | 0.0243 [0.0212, 0.0277] |
| Without purchase history | 0.1049 [0.1033, 0.1066] | 0.3003 [0.2976, 0.3029] | 0.0000 [0.0000, 0.0000] | 0.0022 [0.0013, 0.0033] |
| Without product IDs | 0.1813 [0.1791, 0.1836] | 0.4063 [0.4033, 0.4091] | 0.0053 [0.0039, 0.0068] | 0.0380 [0.0343, 0.0418] |
| Without popularity correction | 0.1019 [0.1002, 0.1037] | 0.2560 [0.2535, 0.2588] | 0.0358 [0.0321, 0.0396] | 0.1146 [0.1080, 0.1211] |
| Without random ID dropout | 0.1828 [0.1806, 0.1849] | 0.4113 [0.4084, 0.4141] | 0.0058 [0.0044, 0.0074] | 0.0381 [0.0343, 0.0422] |
| No text, no catalogue fields | 0.1519 [0.1497, 0.1540] | 0.3642 [0.3613, 0.3670] | 0.0007 [0.0002, 0.0013] | 0.0155 [0.0132, 0.0183] |
| No text, attributes read from photos | not run | not run | not run | not run |

| Ranking, final week | MAP@12 | NDCG@12 | Catalogue shown |
| --- | --- | --- | --- |
| Most popular last week | 0.00875 [0.00830, 0.00920] | 0.01576 [0.01516, 0.01632] | 0.0% |
| Repurchase, then popular | 0.02477 [0.02387, 0.02566] | 0.03396 [0.03296, 0.03499] | 48.4% |
| LightGBM, heuristic candidates | 0.03537 [0.03436, 0.03635] | 0.05185 [0.05070, 0.05307] | 12.7% |
| Same LightGBM features, two-tower + own products | 0.03663 [0.03554, 0.03768] | 0.05434 [0.05318, 0.05563] | 12.7% |
| plus image, text and tower similarity | 0.03704 [0.03606, 0.03806] | 0.05584 [0.05468, 0.05704] | 11.8% |
| plus sequence transformer (full ranker) | 0.03693 [0.03590, 0.03796] | 0.05554 [0.05437, 0.05675] | 11.8% |
| Full ranker without guaranteed own products | 0.03496 [0.03400, 0.03600] | 0.05281 [0.05166, 0.05400] | 7.5% |
