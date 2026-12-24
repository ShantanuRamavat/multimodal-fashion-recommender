# Multimodal fashion recommender

Recommends 12 products to a shopper from a catalogue of 105,542, using purchase history, product photos and text. Trained on H&M's public purchase data (31.8 million purchases) and tested on a final week that no model saw.

**Status: in progress.** Retrieval, ranking, the ablations and a first round of language model reranking are measured. The photo attribute extractor, GPU kernel benchmark and serving load test are written, and their results will be added here when they have been run.

## How it works

1. **Retrieve.** A two-tower model scores the whole catalogue and keeps 500 products. The shopper's own recent products and their colour variants are always included.
2. **Rank.** LightGBM orders the 500 using price, recency, popularity, image and text similarity, and a sequence transformer, and keeps 50.
3. **Rerank, if it helps.** A small model distilled from a tuned 1.5B language model can reorder the 50. It is switched on only when it measurably beats the ranker, and so far it does not.
4. **Fall back.** If the reranker is slow or broken, the ranker's order is served. If that fails too, last week's best sellers are.

## Results so far

All numbers are for the final week (68,984 customers), with 95% intervals from resampling customers. The evaluation code was frozen before any deep model was trained, and a test fails if it changes.

| Ranking | MAP@12 | NDCG@12 |
| --- | --- | --- |
| Most popular last week | 0.0088 | 0.0158 |
| Repurchase, then popular | 0.0248 | 0.0340 |
| LightGBM, heuristic candidates | 0.0354 | 0.0519 |
| Full ranker | **0.0369** | **0.0555** |

The full ranker beats the LightGBM baseline by 4.4% on MAP@12 (paired difference +0.00155, interval +0.00101 to +0.00206).

| Retrieval | Recall@500 | Recall@500, new products |
| --- | --- | --- |
| Full two-tower model | 0.407 | 0.039 |
| Without images | 0.398 | 0.023 |
| Without text | 0.401 | 0.037 |
| Without catalogue fields | 0.376 | 0.024 |
| Without purchase history | 0.300 | 0.002 |
| Without popularity correction | 0.256 | 0.115 |

New products are those with fewer than 5 purchases before the test week. Every ablation, with intervals, is in [results/TABLES.md](results/TABLES.md).

| Reranker (2,000 test customers) | MAP@12 | p95 latency | Cost per 1,000 requests |
| --- | --- | --- | --- |
| None | 0.0373 | | |
| Qwen2.5-1.5B, not tuned | 0.0373 (0.0075 without the ranker's score) | 2,370 ms | $0.25 |
| Qwen2.5-1.5B, tuned with QLoRA | 0.0373 | 2,393 ms | $0.25 |
| Small model distilled from it | 0.0369 | 2.7 ms | $0.0004 |

Costs assume a cloud GPU at $0.526 an hour, fully used. Latency was measured on the laptop GPU.

### What did not work

- **The first language model reranker learned to copy.** Its prompt listed products in the ranker's order, and it put the ranker's first product first 99.9% of the time. With the list shuffled, its scores followed the shown position (correlation 0.89) and its MAP@12 was no better than a random order. The distilled version was 0.4% worse than no reranker (interval 0.1% to 0.7%, all 68,984 customers). A version tuned with the order hidden is next.
- **The sequence transformer adds nothing** once the ranker has the two-tower score (-0.8% MAP@12 on the final week).
- **Random ID dropout did not help new products** here. Results are the same or slightly better without it.
- **The simulated A/B test says the new system loses**, by 10.8% (interval 8.8% to 12.8%). In the real purchases of the same week, the opposite holds: 16.0% of customers bought something from the new system's list, against 14.3% for the baseline. The simulated shoppers respond mostly to popularity and price and cannot see style, so I trust the real purchases more. It is a good reminder of how far a simulation can be from the truth.

## Limits

- The data has purchases but no impressions, so a real click rate can't be computed, and negatives are sampled.
- The photo source has 71,664 of the 105,542 products. They cover 99.7% of purchases in the test week.
- Everything ran on one laptop with a 4 GB GPU, which limited model sizes and training time.

## Run it

```
pip install -e ".[train]"
python scripts/download_data.py --tables --images
bash scripts/run_spark.sh
python -m mfr.ranking.gbm --variant baseline --windows val test
python -m mfr.embeddings.encode
python -m mfr.retrieval.train --name full --weeks 26 --windows rank_train val test --export
python -m mfr.retrieval.merge
python -m mfr.ranking.sequence
python -m mfr.ranking.gbm --variant full --windows val test --export
```

The tests need no H&M data. They build a small synthetic store: `pytest`.

## Data and licence

The code is under the MIT licence. The H&M data is not included and is for non-commercial and academic use only, under the [competition rules](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/rules).
