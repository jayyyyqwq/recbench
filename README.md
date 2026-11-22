# RecBench

A temporal recommender evaluation with cold-start metrics and bootstrap intervals.

## Quickstart

On MovieLens 100K, item-kNN recommended a wider range of movies than popularity at three chronological cutoffs. Every Hit@10 confidence interval for the difference included zero.

Compare item-kNN with popularity and random baselines on a synthetic interaction log.

```sh
go run ./cmd/recbench demo
```

Run `bash run.sh` for checks followed by the demo.

[Ranking and baseline comparison](internal/metrics/metrics.go) · [Metric tests](internal/metrics/metrics_test.go)

## Demo output

### Real interaction benchmark

Use PowerShell from the project root. The script checks the input checksum, keeps ratings of four or five as positive interactions, runs three evaluations, and removes the temporary data. [GroupLens dataset and terms](https://grouplens.org/datasets/movielens/100k/) · [Reproduction script and exact input mirror](examples/movielens.ps1)

```powershell
.\examples\movielens.ps1
```

The filter retained 55,375 of 100,000 ratings. Each run used K = 10 and 1,000 paired bootstrap resamples. The test windows overlap. Interpret the intervals within each cutoff.

| Training share | Evaluated users | Cold-start share | Popularity Hit@10 | Item-kNN Hit@10 | Difference (95% interval) | Coverage, popularity / item-kNN |
| ---: | ---: | ---: | ---: | ---: | --- | --- |
| 70% | 399 | 69% | 0.6967 | 0.6792 | −0.0175 (−0.0426 to +0.0075) | 4.1% / 16.7% |
| 80% | 280 | 68% | 0.6857 | 0.6786 | −0.0071 (−0.0393 to +0.0250) | 3.9% / 15.0% |
| 90% | 153 | 50% | 0.6405 | 0.6209 | −0.0196 (−0.0654 to +0.0327) | 3.8% / 13.0% |

Cold-start users receive the popularity fallback in both arms. The ranking differences therefore come from users with training history. The catalogue coverage gain persisted at all three cutoffs.

### Synthetic demo and local service

![Recommendation metrics, catalog coverage, and gain over popularity](docs/images/demo.png)

Live recommendation response for a known user in a generated interaction log.

![Live recommendation response for a known user in a generated interaction log.](docs/images/http.png)

## Why this exists

A recommender can win on a headline metric by a hair and still be a bad bet.
Published retail studies show models that barely beat the popularity baseline
on hit rate while doing far better on how much of the catalogue they surface,
and where most users are cold-start. A single accuracy number hides all of it.

`recbench` reports the things that decide whether a model is worth shipping:

- a **temporal split**, so the model never sees the future
- a **popularity baseline** and a **random floor**
- **warm vs cold-start** hit rate, separately
- **catalogue coverage**, not just accuracy
- a **bootstrap confidence interval** on the gain over popularity

## What happens when you run it

```mermaid
flowchart LR
    A[interaction log<br/>user,item,ts] --> B[Cut the timeline at 80%]
    B --> C[train: the past]
    B --> D[test: the future]
    C --> E[Fit random, popularity, item-kNN]
    D --> F[Relevant = future items<br/>the user had not seen]
    E --> G[Recommend top-K per test user]
    F --> H[Score]
    G --> H
    H --> I[Hit rate, NDCG, coverage<br/>warm vs cold]
    H --> J[Bootstrap users:<br/>kNN minus popularity<br/>95% interval]
    I --> K[Report]
    J --> K
```

## Quick start

```
model           Hit@10      warm      cold   NDCG@10   coverage
random          0.0388    0.0428    0.0324    0.0098     100.0%
popularity      0.3457    0.2687    0.4703    0.1377       3.3%
item-knn        0.4713    0.4719    0.4703    0.1996      50.2%

item-knn minus popularity, Hit@10: +0.1256  (95% CI +0.1070 to +0.1450)
the gain over popularity is distinguishable from noise
```

Read it like this: the item-kNN gain is real here, it reaches 15x more of the
catalogue, and on cold-start users it is exactly as good as popularity, because
with no history it falls back to popularity. That last line is the part
single-number reports leave out.

**This demo uses synthetic data built to have taste clusters, so the gain is
bigger than you will see on messy real logs.** Run it on your own data before
believing any number.

## Commands

| Command | What it does |
|---|---|
| `recbench demo` | generate data, evaluate, print the report |
| `recbench gen -out data.csv` | write a synthetic log (`-users -items -clusters -events -cold -seed`) |
| `recbench eval data.csv` | evaluate on your log (`-split 0.8 -k 10 -bootstrap 1000`) |
| `recbench serve data.csv` | serve item-kNN over HTTP (`-addr 127.0.0.1:8080`) |

Your log is a CSV with the header `user,item,ts`, where `ts` is an integer
timestamp.

```bash
go run ./cmd/recbench serve data.csv &
curl "http://127.0.0.1:8080/recommend?user=user-00042&k=5"
```

Response shape (item ids will differ):

```json
{"user":"user-00042","known":true,"items":["item-0007","item-0113","item-0020","item-0094","item-0031"]}
```

Unknown users get `"known": false` and the popularity list.

## Definitions

| Term | Meaning |
|---|---|
| relevant item | an item the user touched in the test period and had **not** touched in training |
| Hit@K | share of evaluated users with at least one relevant item in their top K |
| NDCG@K | like Hit@K but rewards hits near the top of the list |
| cold-start user | evaluated user with no training history |
| coverage | distinct items recommended to anyone / items in the catalogue |
| 95% CI | resample users 1000 times, 2.5th to 97.5th percentile of the hit-rate gap |

If the interval contains 0, recbench says so plainly: no evidence the model
beats popularity.

## Models

| Model | Idea |
|---|---|
| `random` | seeded shuffle of the catalogue. Anything below it is broken |
| `popularity` | items touched by the most distinct users |
| `item-knn` | cosine similarity between items from co-occurrence, scored over the user's 20 latest items, top 50 neighbours each, popularity fallback |

Adding a model means implementing three methods (`Name`, `Fit`, `Recommend`)
in `internal/models`. A trained two-tower model can be dropped in the same
way: export its scores and wrap them.

## Limits

- The demo data is synthetic. Treat its numbers as a demonstration of the
  method, not a result.
- Item-kNN here is the only learned model. It is a strong simple baseline, not
  a deep model.
- Each CLI invocation uses one temporal cut. The MovieLens script repeats it with three training shares.
- Input rows are sorted by timestamp on load, because the models read a user's
  latest items off the end of their history.
- The HTTP server fits once at start-up and is not production serving.

## Layout

```
cmd/recbench/       commands
internal/data/      CSV, synthetic generator, temporal split
internal/models/    random, popularity, item-kNN
internal/metrics/   hit rate, NDCG, coverage, bootstrap
internal/server/    /recommend and /healthz
```

```bash
go test -cover ./...
```

## Credit

Inspired by a public retail-recommendation study that reported a near-tie on
accuracy but a large coverage gain and a majority of cold-start users.
recbench is an independent implementation of the evaluation approach, written
from that description.

[MIT licence](LICENSE)
