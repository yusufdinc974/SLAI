# SLAI (Team 14): Does hybrid RAG help Qwen3-8B on Turkish occupational health and safety law?

Research question: with the same generator (Qwen3-8B), does retrieval-augmented generation (BM25 + BGE-M3 dense, fused with RRF, top-5 passages) answer Turkish OHS law questions more correctly than the same model without retrieval?

This README is what the course asks for: setup and versions, seeds, and one command that reproduces the main results table.

> **Status (23 December 2026): the final test-set run of the three RAG systems is not in this repository yet.**
> `results/midproject/answers_test.jsonl` holds only the no-RAG answers, so the command in section 1 cannot produce the final table until the run in section 2 (`--systems bm25,dense,hybrid`) has been completed.

## 1. One command that reproduces the main results table

Once the final run is complete, its answers and judgements are in `results/midproject/answers_test.jsonl` (dev answers: `answers_dev.jsonl`), and the retrieval rankings in `results/retrieval/size_1000_overlap_100/runs.jsonl`. With these files in place, the table is produced on a CPU in about a minute:

```bash
python -m evaluation.final.score_final
```

It writes `results/final/main_table.csv` (one row per system, test set, with 95% intervals), `results/final/scores_final.json` (every number, dev and test, paired tests, decision) and `results/final/errors_test.csv` (every wrong answer with an automatic error category).

Before the first run, create the passage files once (they are generated, not committed):

```bash
python -m document_processing.main
python -m document_processing.chunking.chunker
```

## 2. Setup and library versions

CPU scoring only needs Python 3.10+ and `python-docx`, `PyMuPDF` (document parsing); the scoring code itself uses only the standard library.

```bash
pip install -r requirements.txt
```

Generation needs a CUDA GPU. The baseline and dev answers came from a Colab L4 (24 GB); the final test answers of the three RAG systems came from a Colab T4 (15 GB). Versions used (see `docs/MIDPROJECT_README.md` and the notebook `final_run/SLAI_final_test_run.ipynb`):

| Library | Baseline + dev run (L4) | Final test run (T4) |
|---|---|---|
| transformers | 5.22.2 | 5.27.1 |
| bitsandbytes | 0.50.2 | 0.51.0 |
| torch | 2.14.1+cu130 | 2.14.1+cu130 |
| Model | `Qwen/Qwen3-8B`, 4-bit NF4, fp16 compute | same |

Note on the T4 run: with long RAG prompts a batch of 8 can run out of GPU memory on a T4, so `generate_and_judge.py` splits a batch in half and retries when that happens (`gen_batch`). Decoding is greedy, so this does not change the intended outputs, but padding differences between batch compositions and library versions can change a few answers slightly compared with an L4 run.

Re-generating the answers (GPU), after the chunk files exist:

```bash
# baseline (no retrieval) on the frozen test split
python -m evaluation.midproject.generate_and_judge --split test --systems norag --allow-test
# RAG systems on the frozen test split (only allowed for the final report)
FINAL_REPORT=1 python -m evaluation.midproject.generate_and_judge --split test --systems bm25,dense,hybrid --allow-test
# dev split, all four systems
python -m evaluation.midproject.generate_and_judge --split dev --systems norag,bm25,dense,hybrid
```

## 3. Seeds

| What | Seed / setting |
|---|---|
| Dev/test split (stratified by 10 question categories, 4 dev + 8 test each) | 20261111 (`evaluation/midproject/make_split.py`) |
| Bootstrap intervals (1,000 resamples) and paired bootstrap | 0 |
| Generation | greedy decoding (`do_sample=False`), thinking off, max 512 new tokens: deterministic, so there is nothing to seed |

## 4. Data

The course code upload (zip) does not include the datasets; this is where they come from. In this repository they are under `data/`.

- **Legal texts** (3 laws: 6331, 4857, 5510; 17 regulations): Presidency of Türkiye Legislation Information System, https://www.mevzuat.gov.tr. Official legislation is not protected by copyright (Law 5846, Art. 31). Put the `.docx` files into `data/raw/laws` and `data/raw/regulations`.
- **Questions and reference answers**: `data/answers/answers_120.json` (120 Turkish questions with gold article references and reference answers, written and labelled by the team).
- **Frozen split**: `data/eval/split_midproject.json` (40 dev / 80 test question ids).

## 5. Rules fixed before the RAG results

`docs/eval_protocol_midproject.md` was written before any RAG answer existed. It fixes the systems, the metrics, the smallest difference we call real (answer correctness: at least 5 percentage points and a 95% paired-bootstrap interval above 0; retrieval: at least 0.08 MRR@5) and the rule that the test split is used for the RAG systems only once, in the final run.

## 6. Folder map

| Path | What |
|---|---|
| `document_processing/` | parse the legal texts and cut them into article-aware passages (1,000 characters, 100 overlap) |
| `retrieval/`, `embeddings/` | BM25, BGE-M3 dense, RRF fusion (k = 60, 20 candidates each, top-5 used) |
| `evaluation/midproject/` | split, retrieval metrics, generation + judge, mid-project scoring |
| `evaluation/final/score_final.py` | final scoring on the test split (the command above) |
| `results/midproject/`, `results/final/` | answers, judgements, scores |
| `final_run/` | Colab notebook used for the final test-set run |
