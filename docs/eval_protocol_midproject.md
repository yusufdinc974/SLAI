# Evaluation protocol (fixed BEFORE any RAG result was produced)

Written: 2026-11-11 (evening), before any retrieval-augmented answer was generated or scored.

## Question set
- 120 labelled questions: `data/answers/answers_120.json` (gold article(s), reference answer).
- Frozen split `data/eval/split_midproject.json` (seed 20261111, stratified by category): **40 dev / 80 test**, train = 0 (no training).
- 5 questions are marked `answerable = hayir` (the regulation is not in our corpus). They are reported separately (does the system refuse?) and are NOT part of the accuracy / retrieval averages.
- Test set rule: used for the baseline only until the final report. The RAG systems are run on test once, at the end, with a configuration chosen on dev.
- The 150-question set (`isg_150_kullanilabilir_qa.json`) is NOT used for headline results (only 20 distinct question texts).

## Systems (one controlled change: the retrieved passages)
| id | system | context given to Qwen3-8B |
|---|---|---|
| S0 | no-RAG baseline | none |
| S1 | BM25 RAG | top-5 BM25 passages |
| S2 | dense RAG | top-5 BGE-M3 dense passages |
| S3 | hybrid RAG | top-5 BM25 + dense fused with RRF (k=60, candidates 20) |

Same generator for all: Qwen/Qwen3-8B, 4-bit NF4, greedy decoding, thinking off, max 512 new tokens.
Chunking fixed in advance: `size_1000_overlap_100` (team default). Other chunk sizes only on dev, as a sensitivity check.

## Metrics
- **Primary (answer): answer correctness** = % of answerable questions whose answer is judged consistent with the reference answer (binary judge, Qwen3-8B, greedy, reference answer + question shown). 30 judge decisions are audited by hand.
- **Retrieval (S1-S3):** Hit@5 (at least one gold article in top-5), Recall@5 (share of gold articles in top-5), MRR@5 (rank of first gold article; only top-5 is stored). Match = same document_id + article number.
- **Citation accuracy (S1-S3):** at least one cited passage belongs to a gold article.
- Diagnostic only: token F1 against the reference answer.

## Spread and significance
- Greedy decoding is deterministic, so seeds do not change the output. Spread = **95% bootstrap interval over questions** (1,000 resamples, seed 0). System comparisons use the **paired** bootstrap and McNemar's exact test.

## Smallest difference we will call real (fixed now)
- Answer correctness: **at least 5 percentage points** AND the 95% paired-bootstrap interval of the difference excludes 0 (McNemar p < 0.05).
- Retrieval: **at least 0.08 MRR@5** AND interval excluding 0.
- Anything smaller is reported as "no clear difference".

## Known limitations (stated in advance)
- Gold labels were made by one person with retrieval suggestions (`data/eval/questions_labeling.csv`); this can favour the retrieval method that produced the suggestions. No second-labeller agreement has been measured yet.
- Judge and generator are the same model; absolute correctness is optimistic or noisy, comparisons between systems use the same judge.
