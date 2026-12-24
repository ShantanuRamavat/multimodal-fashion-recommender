Square brackets are 95% confidence intervals from resampling customers. New items had fewer than 5 purchases before the test week.

| Retrieval, final week | Recall@100 | Recall@500 | New items recall@100 | New items recall@500 |
| --- | --- | --- | --- | --- |
| Full model | not run | not run | not run | not run |
| Without images | not run | not run | not run | not run |
| Without text | not run | not run | not run | not run |
| Without catalogue fields | not run | not run | not run | not run |
| Without purchase history | not run | not run | not run | not run |
| Without product IDs | not run | not run | not run | not run |
| Without popularity correction | not run | not run | not run | not run |
| Without random ID dropout | not run | not run | not run | not run |
| No text, no catalogue fields | not run | not run | not run | not run |
| No text, attributes read from photos | not run | not run | not run | not run |

| Ranking, final week | MAP@12 | NDCG@12 | Catalogue shown |
| --- | --- | --- | --- |
| Most popular last week | 0.00875 [0.00830, 0.00920] | 0.01576 [0.01516, 0.01632] | 0.0% |
| Repurchase, then popular | 0.02477 [0.02387, 0.02566] | 0.03396 [0.03296, 0.03499] | 48.4% |
| LightGBM on heuristic candidates | 0.03537 [0.03436, 0.03635] | 0.05185 [0.05070, 0.05307] | 12.7% |
| Two-tower candidates, no similarity score | not run | not run | not run |
| plus two-tower similarity (no sequence model) | not run | not run | not run |
| plus sequence transformer (full ranker) | not run | not run | not run |
