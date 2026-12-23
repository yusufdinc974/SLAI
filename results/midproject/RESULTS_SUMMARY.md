# Results so far: with and without RAG (mid-project stage)

Model for all systems: Qwen3-8B (4-bit), greedy decoding. Correctness is judged by Qwen3-8B (yes/no) against the reference answer, on answerable questions only.

## Question dataset

| Item | Value |
|---|---|
| Type | Natural, open-ended Turkish occupational health and safety law questions, written and labelled by the team |
| Labels per question | Correct article(s) and a reference answer |
| Size | 120 questions (10 categories, 12 each) |
| Answerable from the documents | 115 (5 are outside them) |
| Dev set | 40 questions (39 answerable) |
| Test set, frozen before any RAG result | 80 questions (76 answerable) |
| Training set | None (nothing is trained) |
| Documents searched | 3 laws and 17 regulations, cut into 2,267 passages |
| Split seed | 20261111 |

File: `data/answers/answers_120.json`; split: `data/eval/split_midproject.json`. The 150 multiple-choice questions are not used in any result here.

## Without RAG, test set (76 answerable questions)

| System | Correct | 95% interval |
|---|---|---|
| No RAG | 8/76 (10.5%) | 3.9% to 18.4% |

## First RAG results, dev set (39 answerable questions)

| System | Correct | Hit@5 | MRR@5 |
|---|---|---|---|
| No RAG | 5/39 (13%) | – | – |
| BM25 RAG | 19/39 (49%) | 0.90 | 0.79 |
| Dense RAG (BGE-M3) | 13/39 (33%) | 0.90 | 0.83 |
| Hybrid RAG (BM25 + BGE-M3, RRF) | 18/39 (46%) | 0.97 | 0.77 |

Paired differences on dev (95% interval):

- Hybrid minus no RAG: +33 points (+15 to +51), McNemar p = 0.002.
- Hybrid minus dense: +13 points (-8 to +33), p = 0.33, so not a clear difference.

## How to read this

- The dev numbers are **not test results** and must not be reported as such.
- The RAG systems have **not been run on the test set** yet.
- 10.5% (test) and 13% (dev) come from different question sets.

## Raw files

- `results/midproject/answers_dev.jsonl`: answers and judgements of all four systems on dev.
- `results/midproject/answers_test.jsonl`: no-RAG answers and judgements on test.
- `results/midproject/retrieval_dev_size_1000_overlap_100.json`: retrieval metrics on dev.
