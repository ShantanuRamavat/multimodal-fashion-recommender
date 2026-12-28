# Multimodal fashion recommender

Recommends 12 products to a shopper from a catalogue of 105,542, using purchase history, product photos and text. Trained on H&M's public purchase data (31.8 million purchases) and tested on a final week that no model saw.

**[Try the demo](https://huggingface.co/spaces/Shantanu-24/multimodal-fashion-recommender)** or **[watch the 80-second video](docs/demo.mp4)**. The shoppers in both are made up. The online demo shows the service's saved answers, and the video was recorded from the running service.

[![Choosing a shopper and getting 12 products](docs/demo.gif)](docs/demo.mp4)

## How it works

1. **Retrieve.** A two-tower model scores the whole catalogue and keeps 500 products. The shopper's own recent products and their colour variants are always included.
2. **Rank.** LightGBM orders the 500 using price, recency, popularity, image and text similarity, and a sequence transformer, and keeps 50.
3. **Rerank, if it helps.** A small model distilled from a tuned 1.5B language model can reorder the 50. It is switched on only when it measurably beats the ranker, and so far it does not.
4. **Fall back.** If the reranker is slow or broken, the ranker's order is served. If that fails too, last week's best sellers are.

## Results

All numbers are for the final week (68,984 customers), with 95% intervals from resampling customers. The evaluation code was frozen before any deep model was trained, and a test fails if it changes.

| Ranking | MAP@12 | NDCG@12 |
| --- | --- | --- |
| Most popular last week | 0.0087 | 0.0158 |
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
| Tuned with QLoRA, shown the ranker's order | 0.0373 | 2,393 ms | $0.25 |
| Tuned with QLoRA, order hidden | 0.0375 (0.0282 without the ranker's score) | 2,412 ms | $0.25 |
| Small model distilled from the second one | 0.0374 | 2.8 ms | $0.0004 |

Costs assume a cloud GPU at $0.526 an hour, fully used. Latency was measured on the laptop GPU. None of these differences from the ranker is larger than chance. The small model is cheap enough to test on all 68,984 customers, where it changes MAP@12 by -0.25% (interval -0.84% to +0.28%).

| Attributes read from photos (1,000 test photos) | Colour | Pattern | Garment type |
| --- | --- | --- | --- |
| SmolVLM-256M, not tuned, JSON forced | 0.079 | 0.129 | 0.051 |
| SmolVLM-256M, tuned with LoRA | 0.786 | 0.763 | 0.773 |
| CLIP, not tuned | 0.544 | 0.378 | 0.705 |
| Linear classifier on CLIP photo vectors | **0.824** | **0.788** | **0.829** |

Accuracy is measured against H&M's own catalogue labels. Without a forced schema, the untuned model never returned valid JSON and the tuned model always did.

**Those labels are often wrong.** I judged 200 photos by hand, picked at random from the 678 cases where the tuned model and the catalogue disagree:

| Who was right? | Colour (70) | Pattern (63) | Garment type (67) | All (200) |
| --- | --- | --- | --- | --- |
| The model | 31 | 42 | 41 | **114 (57%)** |
| The catalogue | 18 | 16 | 21 | 55 (28%) |
| Both are fair | 19 | 5 | 5 | 29 (15%) |
| Neither | 2 | 0 | 0 | 2 (1%) |

The model was right in 57% of them (interval 50% to 64%), so the accuracy scores above are too low. I did not review the linear classifier's disagreements, so I can't say which of the two is better against the truth. One person judged, and could see which label came from where.

Do these attributes help retrieval? Take away the text and the catalogue fields, and recall@500 is 0.364. Add the attributes read from photos, and it is 0.381, a clear gain. For new products it goes from 0.0155 to 0.0176, but the two intervals overlap, so that may be chance. The real catalogue fields and text are still better (0.407 overall, 0.039 for new products).

| Exact top-500 search over 105,542 products | PyTorch | FAISS | CUDA kernel in this repo |
| --- | --- | --- | --- |
| 1 customer per batch | **1,495** | 1,016 | 667 |
| 64 customers per batch | 24,825 | 22,832 | **29,308** |
| 1,024 customers per batch | 28,822 | 19,053 | **35,801** |
| 4,096 customers per batch | 24,686 | 23,213 | **36,513** |

Customers per second on a GTX 1650 Ti, timed from main memory to main memory. All three return the same products. The kernel finds a score threshold for each customer from a sample and never stores the scores below it, so it uses 114 MB at 4,096 customers where PyTorch uses 1,754 MB (PyTorch would use less with smaller batches). At one customer it loses, because it always works on blocks of 64. About 70% of its time goes on scoring, which reads memory at 46 GB/s on a card that can do about 192 GB/s, so arithmetic is the limit and not memory.

| The API on the laptop's CPU | Requests per second | p50 | p95 |
| --- | --- | --- | --- |
| 1 request at a time | 60 | 16 ms | 18 ms |
| 4 at a time | 133 | 30 ms | 34 ms |
| 16 at a time | 121 | 136 ms | 165 ms |
| 4 at a time, small reranker forced on | 124 | 32 ms | 38 ms |

The target was set before testing: p95 at or below 100 ms at 20 requests per second. The first version missed it (p95 of 100 ms at 19 requests per second, and worse with more load). NumPy, LightGBM and ONNX Runtime were each starting threads for every CPU and fighting over the cores. Giving NumPy one thread, and letting idle threads sleep, fixed it. With one request at a time, ranking takes about 7 ms, searching the catalogue 4 ms and the customer's vector 1 ms. The load generator ran on the same laptop.

If Redis goes down, the first few requests wait up to 50 ms each and the rest skip the cache. If the reranker is too slow, the ranker's list is served, and an unknown customer gets best sellers. All three were checked on the running service.

**Weekly retraining.** Replaying five weeks, a model retrained on the newest data beat the current one every week, with recall@100 between 3.5% and 77% higher. The promotion gate accepted two of the five and rejected three, because recall for new products had dropped by more than 5%. Rolling back to the previous model and returning was also tested.

### What did not work

- **The promotion gate was too strict.** Its rule for new products compares two very small numbers. In the first week it rejected a better model because recall@100 went from 0.0014 to 0.0005 among 7,505 customers, which is like finding products for 3 or 4 customers where the old model found them for 10. By the fourth week the model in use had fallen to 0.100, against 0.177 for the retrained one. The rule should ask whether the loss is larger than chance, as the overall rule does. I have left it as it was, since changing it after seeing these results would make the replay look better than it was.
- **The first language model reranker learned to copy.** Its prompt listed products in the ranker's order, and it put the ranker's first product first 99.9% of the time. With the list shuffled, its scores followed the shown position (correlation 0.89) and its MAP@12 was no better than a random order. The distilled version was 0.4% worse than no reranker (interval 0.1% to 0.7%, all 68,984 customers). Tuning again with the order hidden fixed the copying: alone it now scores 0.0282, where a random order scores 0.0097. It still adds nothing measurable to the ranker.
- **A vision-language model was not needed for the attributes.** A linear classifier on CLIP vectors agrees with the catalogue more often on all three fields and is much cheaper.
- **The sequence transformer adds nothing** once the ranker has the two-tower score (-0.8% MAP@12 on the final week).
- **Random ID dropout did not help new products** here. Results are the same or slightly better without it.
- **The simulated A/B test says the new system loses**, by 10.8% (interval 8.8% to 12.8%). In the real purchases of the same week, the opposite holds: 16.0% of customers bought something from the new system's list, against 14.3% for the baseline. The simulated shoppers respond mostly to popularity and price and cannot see style, so I trust the real purchases more. It is a good reminder of how far a simulation can be from the truth.

The reasoning behind the design, and answers to the obvious questions, are in [docs/writeup.md](docs/writeup.md).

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

Then serve it. The dashboard is on port 13000, Prometheus on 19090 and the demo page on 8000:

```
python -m mfr.serving.export
docker compose up -d --build
python scripts/load_test.py
```

Other parts: `python -m mfr.pipeline.retrain --weeks 6` (weekly retraining with a promotion gate), `python -m mfr.serving.batch` (nightly batch), `docker compose --profile events up -d` (adds Kafka and ClickHouse), and `python -m mfr.serving.invented` with `python scripts/make_space.py` (made-up shoppers and the files for the public demo).

The tests need no H&M data. They build a small synthetic store: `pytest`.

## Data and licence

The code is under the MIT licence. The H&M data is not included and is for non-commercial and academic use only, under the [competition rules](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/rules).
