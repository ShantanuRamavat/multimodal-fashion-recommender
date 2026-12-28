# What I built, what helped, and what did not

The question: how much do product photos and a tuned language model add to a strong ordinary recommender, and is the extra latency worth it?

The short answer, on the final week of H&M purchases that no model saw:

- Photos help retrieval a little overall (recall@500 0.407 with them, 0.398 without) and a lot for new products (0.039 against 0.023).
- The whole system beats a LightGBM baseline by 4.4% on MAP@12.
- The tuned language model adds nothing measurable to the ranker, and it takes 2.4 seconds per request. It is not served.

Every number with its interval is in [results/TABLES.md](../results/TABLES.md).

## Why separate retrieval and ranking?

The two stages have different jobs. Retrieval has to look at all 105,542 products, so its score must be cheap: one dot product per product, with the product vectors computed ahead of time. That rules out features that depend on the shopper and the product together, such as "has this shopper bought another colour of this shirt?" or "how does this price compare with what they usually pay?"

Ranking looks at only 500 products, so it can afford those features. They matter: the two-tower score alone gives a MAP@12 of 0.0177, and the ranker on top of it gives 0.0369.

The split has a cost. A product that retrieval misses can never be ranked. Shoppers often buy the same product again, so their own recent products and the colour variants are always added to the 500. Without that, MAP@12 falls from 0.0369 to 0.0350.

## How do in-batch negatives bias the model?

In training, each shopper's purchase is compared with the other purchases in the batch, which act as the wrong answers. A best seller appears in many batches, so it is used as a wrong answer far more often than a rare product. The model learns to push best sellers down for a reason that has nothing to do with taste.

The correction subtracts the log of how often each product is expected to appear in the batch from its score during training. I also add 4,096 products drawn evenly from the catalogue to each batch, so rare products are seen as wrong answers too, and I hide "wrong answers" that the shopper did buy that week.

Of everything I tried removing from the retrieval model, this correction hurt the most overall: recall@500 falls from 0.407 to 0.256 without it. Removing purchase history gives 0.300. It is a trade, though: for new products, recall@500 is 0.115 without it and 0.039 with it. A model that is biased against best sellers shows more new products. Anyone who cares mostly about new products should tune this setting, not just switch it on.

## What did the language model add that the ranker missed?

Nothing I could measure. That took two rounds to establish.

In the first round, the prompt listed the 50 products in the ranker's order. The tuned model looked as good as the ranker because it had learned to copy that order. When I shuffled the list, its scores followed the position shown (correlation 0.89) and it was no better than a random order.

In the second round I tuned it with the order hidden. Now it had to read the products, and it did learn something: alone it scores 0.0282, against 0.0075 for the same model untuned. But the ranker alone scores 0.0373, and mixing the two gives 0.0375, a difference that could easily be chance.

My explanation is that the ranker already has what matters here, which is mostly recency, repeat purchases and popularity, in exact numbers. The language model gets a rougher version of the same facts as text.

Distillation did work as engineering. The small model runs in 2.8 ms at p95 instead of 2,412 ms, at about $0.0004 per 1,000 requests instead of $0.25. It is wired into the API with a time limit and a fallback, and the bundle switches it on only if it beats the ranker with 95% confidence. It does not, so it is off.

## Offline scores rose. Why might online conversion fall?

- **The test only rewards what shoppers found by themselves.** H&M's data has no record of what people were shown. A product that someone would have bought if they had seen it counts as a mistake.
- **Predicting a purchase is not causing one.** Repeat purchases are easy to predict, and many would happen without a recommendation.
- **The offline gain is small.** 4.4% on MAP@12 can disappear behind slower pages, products out of stock, or a list of 12 products that all look alike.
- **People see lists, not scores.** The offline metric treats each product separately and ignores variety.

My simulated A/B test is an example of how much depends on assumptions. It says the new system loses by 10.8%, while the real purchases of the same week favour it (16.0% of customers bought something from its list, against 14.3%). The simulated shoppers mostly respond to popularity and price and cannot see style. Only a real test would settle it, and the code for sizing one, assigning shoppers and reporting intervals is here.

Exploring new products also has a price. In simulation, a bandit raised the share of views going to new products from 0.2% to 18.7%, and sales fell by 6.5% over 60 days.

## How would you recommend a product added five minutes ago?

The product tower can score it straight away, because it doesn't need sales. Its photo, description and catalogue fields go through the encoder, and the result is one vector that is added to the index. Nothing is retrained. In training, product IDs are hidden at random and for products with few sales, so the model has practised on products it cannot recognise.

How well does this work? Modestly. For products with fewer than 5 earlier purchases, recall@500 is 0.039, against 0.407 over all purchases. Photos are a big part of what there is: without them it drops to 0.023. Hiding IDs at random, which I expected to help, made no difference.

If the catalogue fields are missing too, a model can read colour, pattern and garment type from the photo. That raised overall recall@500 from 0.364 to 0.381 when no text or catalogue data was available, but the gain for new products was within noise.

In a real shop I would also reserve a few places in the list for new products and log the probability of showing each one, so the results can be evaluated fairly later. The simulation includes this. One limit of the present service: it loads the product vectors when it starts, so a new product needs a new export and a restart. Adding vectors to a running service is not built.

## Was the latency worth it?

Without the language model there is not much latency to pay for. The API answers in 34 ms at p95 while handling 133 requests per second on a laptop CPU, against a target of 100 ms at 20 requests per second that I set before testing. Ranking takes the largest share.

Two things went wrong first. The service missed the target because three libraries were each starting threads for every CPU. And when I switched Redis off, requests hung for more than 5 seconds: the client's timeout does not cover looking up a host that has disappeared. My unit test had missed it, because it simulated an error that came back at once. Cache calls now have a hard limit of 50 ms, and after three failures in a row the cache is skipped for 10 seconds.

The small distilled reranker would add about 4 ms at p95. It is off because of quality, not speed.

## Does weekly retraining matter?

Yes, a lot. Over a five-week replay, a model left alone fell from a recall@100 of 0.124 to 0.100 in four weeks, while the retrained one reached 0.177 in that fourth week.

It also showed a mistake in my promotion gate, which rejected three better models over losses on new products that amount to between about 7 and 10 customers out of 7,500 to 10,000. The gate should test whether such a loss is larger than chance. I kept the original rule in the reported results.

## What limits the GPU kernel?

It scores a block of 64 customers against the whole catalogue, estimates from a sample the score each customer's 500th product is likely to have, and stores only the scores above that. Then it sorts the few that are left. The results match PyTorch's exactly.

About 70% of its time at 1,024 customers per batch goes on computing scores. That step reads product vectors at 46 GB/s, and the card can deliver about 192 GB/s, so memory is not what holds it back. Arithmetic is. The gain over PyTorch, up to 1.5 times, comes from not writing out and searching all the scores.

It is slower than PyTorch at 1 and 8 customers per batch, because it always does the work of a block of 64. The API answers one customer at a time on the CPU, so it does not use this kernel. It would pay off in a large batch job on a GPU.

## Choices worth explaining

- **No vLLM.** It needs Linux and does best with more memory than the 4 GB on this laptop's GPU. The language model was run with Hugging Face Transformers in 4-bit. Its latency of 2.4 seconds would be lower on a better setup, but quality is the reason it is not used, and faster serving would not change that.
- **Small language models.** I chose Qwen2.5-1.5B and SmolVLM-256M to fit in 4 GB. A larger model might do better, and I have not tested one.
- **A linear classifier instead of the vision-language model.** On CLIP photo vectors it agrees with H&M's labels more often for colour, pattern and garment type, and it is far cheaper. I would start with it in production.
- **The labels are not the truth.** I judged 200 random cases where the vision-language model and the catalogue disagree. The model was right in 114, the catalogue in 55, both were fair in 29 and neither in 2. Accuracy against the catalogue therefore understates the model. To compare it fairly with the linear classifier, I would have to review that one's disagreements too, ideally without showing which label came from where.
- **The evaluation code was frozen first.** It was written before any deep model was trained, and a test fails if the file changes.
