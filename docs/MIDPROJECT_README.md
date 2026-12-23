# Mid-project evaluation: how to reproduce

Everything below is deterministic (greedy decoding, fixed split seed, bootstrap seed 0).

| Step | Command | Needs |
|---|---|---|
| 1. Frozen split (40 dev / 80 test) | `python -m evaluation.midproject.make_split` | CPU |
| 2. Retrieval metrics on dev (BM25 / dense / hybrid) | `python -m evaluation.midproject.eval_retrieval --split dev` | CPU, `data/chunks` (run `python -m document_processing.main` and `python -m document_processing.chunking.chunker` first) |
| 3. **Baseline (no RAG) on the frozen test set** + judge | `python -m evaluation.midproject.generate_and_judge --split test --systems norag --allow-test` | CUDA GPU (Qwen3-8B 4-bit), e.g. Colab L4 |
| 4. RAG systems on dev + judge | `python -m evaluation.midproject.generate_and_judge --split dev --systems norag,bm25,dense,hybrid` | CUDA GPU |
| 5. Scores, bootstrap CIs, error taxonomy | `python -m evaluation.midproject.score_midproject` | CPU |

Rules (see `docs/eval_protocol_midproject.md`, written before any RAG result):
- The test split is sealed for the RAG systems until the final report (`FINAL_REPORT=1` is required to run them on test).
- Answer correctness = Qwen3-8B judge vs. the reference answer, answerable questions only; 95% bootstrap interval over questions.

Versions used: transformers 5.22.2, bitsandbytes 0.50.2, torch 2.14.1+cu130, Qwen/Qwen3-8B (4-bit NF4).
