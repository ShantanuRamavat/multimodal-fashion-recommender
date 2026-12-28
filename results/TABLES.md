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
| No text, attributes read from photos | 0.1611 [0.1589, 0.1632] | 0.3808 [0.3778, 0.3836] | 0.0008 [0.0002, 0.0014] | 0.0176 [0.0150, 0.0202] |

| Ranking, final week | MAP@12 | NDCG@12 | Catalogue shown |
| --- | --- | --- | --- |
| Most popular last week | 0.00875 [0.00830, 0.00920] | 0.01576 [0.01516, 0.01632] | 0.0% |
| Repurchase, then popular | 0.02477 [0.02387, 0.02566] | 0.03396 [0.03296, 0.03499] | 48.4% |
| Two-tower score alone | 0.01766 [0.01700, 0.01832] | 0.03053 [0.02968, 0.03137] |  |
| Sequence transformer alone | 0.01105 [0.01057, 0.01152] | 0.02025 [0.01961, 0.02089] |  |
| LightGBM, heuristic candidates | 0.03537 [0.03436, 0.03635] | 0.05185 [0.05070, 0.05307] | 12.7% |
| Same LightGBM features, two-tower + own products | 0.03642 [0.03534, 0.03751] | 0.05397 [0.05278, 0.05526] | 12.4% |
| plus image, text and tower similarity | 0.03721 [0.03619, 0.03821] | 0.05610 [0.05490, 0.05732] | 11.7% |
| plus sequence transformer (full ranker) | 0.03692 [0.03589, 0.03791] | 0.05554 [0.05432, 0.05673] | 11.8% |
| Full ranker without guaranteed own products | 0.03496 [0.03400, 0.03600] | 0.05281 [0.05166, 0.05400] | 7.5% |

| Reranker, 2,000 test customers | MAP@12 | MAP@12 without the ranker's score | Weight chosen on validation | MAP@12 change, all test customers | p95 ms, one request | Cost per 1,000 requests |
| --- | --- | --- | --- | --- | --- | --- |
| No reranker | 0.0373 [0.0311, 0.0439] | 0.0373 [0.0311, 0.0439] | 0.0 |  | 0.0 | $0.0000 |
| Language model, not tuned | 0.0373 [0.0311, 0.0439] | 0.0075 [0.0055, 0.0098] | 0.0 |  | 2,370.0 | $0.2507 |
| Tuned (QLoRA), shown the ranker's order | 0.0373 [0.0313, 0.0439] | 0.0372 [0.0311, 0.0436] | 0.7 |  | 2,393.4 | $0.2508 |
| Tuned (QLoRA), ranker's order hidden | 0.0375 [0.0316, 0.0440] | 0.0282 [0.0231, 0.0334] | 0.2 |  | 2,412.4 | $0.2525 |
| Small model distilled from the first tuned model | 0.0369 [0.0307, 0.0435] | 0.0359 [0.0298, 0.0421] | 0.5 | -0.4 [-0.7, -0.1]% | 2.7 | $0.0004 |
| Small model distilled from the second (order hidden) | 0.0374 [0.0313, 0.0439] | 0.0314 [0.0261, 0.0369] | 0.3 | -0.2 [-0.8, 0.3]% | 2.8 | $0.0004 |
| Same small model, purchases only | 0.0382 [0.0321, 0.0450] | 0.0269 [0.0222, 0.0325] | 0.2 | -0.1 [-0.5, 0.3]% | 2.7 | $0.0004 |

Cost assumes a cloud GPU at $0.526 per hour, fully used. Latency was measured on the 4 GB laptop GPU.

| Attributes from photos, 1,000 test photos | Colour accuracy | Pattern accuracy | Garment type accuracy | Mean macro F1 | Invalid JSON without the schema |
| --- | --- | --- | --- | --- | --- |
| Vision-language model, not tuned | 0.079 [0.064, 0.096] | 0.129 [0.110, 0.153] | 0.051 [0.037, 0.065] | 0.008 | 100.0% |
| Vision-language model, tuned (LoRA) | 0.786 [0.762, 0.808] | 0.763 [0.735, 0.786] | 0.773 [0.750, 0.795] | 0.555 | 0.0% |
| CLIP, not tuned | 0.544 [0.512, 0.571] | 0.378 [0.345, 0.407] | 0.705 [0.678, 0.733] | 0.454 |  |
| Linear classifier on CLIP photo vectors | 0.824 [0.802, 0.845] | 0.788 [0.762, 0.813] | 0.829 [0.805, 0.851] | 0.638 |  |

| Hand review, 200 disagreements: who was right? | Colour | Pattern | Garment type | All |
| --- | --- | --- | --- | --- |
| The model | 31 | 42 | 41 | 114 |
| The catalogue | 18 | 16 | 21 | 55 |
| Both are fair | 19 | 5 | 5 | 29 |
| Neither | 2 | 0 | 0 | 2 |

| Exact top-500 search, customers per batch | PyTorch, customers/s (GPU memory) | FAISS | This project's CUDA kernel |
| --- | --- | --- | --- |
| 1 | 1,495 (142 MB) | 1,016 (178 MB) | 667 (108 MB) |
| 8 | 7,700 (54 MB) | 6,366 (126 MB) | 5,019 (58 MB) |
| 64 | 24,825 (80 MB) | 22,832 (126 MB) | 29,308 (58 MB) |
| 256 | 23,854 (160 MB) | 14,269 (334 MB) | 34,466 (66 MB) |
| 1024 | 28,822 (468 MB) | 19,053 (542 MB) | 35,801 (116 MB) |
| 4096 | 24,686 (1,754 MB) | 23,213 (542 MB) | 36,513 (114 MB) |

| API | Requests in flight | Requests/s | p50 ms | p95 ms |
| --- | --- | --- | --- | --- |
| as served | 1 | 60.2 | 16 | 18 |
| as served | 2 | 105.8 | 19 | 21 |
| as served | 4 | 133.3 | 30 | 34 |
| as served | 8 | 121.2 | 67 | 80 |
| as served | 16 | 121.1 | 136 | 165 |
| with the reranker forced on | 1 | 49.4 | 20 | 24 |
| with the reranker forced on | 2 | 91.1 | 22 | 24 |
| with the reranker forced on | 4 | 124.1 | 32 | 38 |
| with the reranker forced on | 8 | 114.4 | 70 | 84 |
| with the reranker forced on | 16 | 114.3 | 141 | 178 |

Target, set before testing: p95 at or below 100 ms at 20 requests per second.

| Week starting | Recall@100, current model | Recall@100, retrained | New items, current | New items, retrained | Decision |
| --- | --- | --- | --- | --- | --- |
| 2020-08-12 | 0.1241 | 0.1285 | 0.0014 | 0.0005 | kept the old model: new_products drops 66.7% (limit 5%) |
| 2020-08-19 | 0.1097 | 0.1301 | 0.0029 | 0.0020 | kept the old model: new_products drops 33.8% (limit 5%) |
| 2020-08-26 | 0.1020 | 0.1484 | 0.0019 | 0.0008 | kept the old model: new_products drops 55.6% (limit 5%) |
| 2020-09-02 | 0.1001 | 0.1767 | 0.0024 | 0.0026 | promoted |
| 2020-09-09 | 0.1620 | 0.1729 | 0.0029 | 0.0101 | promoted |
