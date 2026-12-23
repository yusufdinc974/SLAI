"""Retrieval metrics (Hit@5, Recall@5, MRR@5) for BM25 / dense / hybrid on the labelled questions.

The test split is sealed: it can only be scored with --allow-test (final report only).
Run:  python -m evaluation.midproject.eval_retrieval --split dev
"""
import argparse, json
from pathlib import Path
from .common import *


def score(experiment, split, allow_test=False):
    if split == "test" and not allow_test:
        raise SystemExit("test split is sealed for methods; pass --allow-test only for the final report")
    qs = load_questions(split)
    P = load_passages(experiment)
    runs = {}
    for line in (ROOT / "results" / "retrieval" / experiment / "runs.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line); runs[(r["question_id"], r["method"])] = r["results"][:5]
    per = {m: {"hit": [], "recall": [], "mrr": []} for m in ("bm25", "dense", "hybrid")}
    ids = []
    for q in qs:
        gold = gold_refs(q); ids.append(q["question_id"])
        for m in per:
            keys = [P[x["passage_id"]][:3] for x in runs[(q["question_id"], m)]]
            found = {k for k in keys if k in gold}
            per[m]["hit"].append(1.0 if found else 0.0)
            per[m]["recall"].append(len(found) / len(gold))
            rr = 0.0
            for rank, k in enumerate(keys, 1):
                if k in gold:
                    rr = 1.0 / rank; break
            per[m]["mrr"].append(rr)
    out = {"experiment": experiment, "split": split, "n": len(qs), "question_ids": ids, "systems": {}, "paired": {}}
    for m, v in per.items():
        out["systems"][m] = {k: bootstrap_ci(x) for k, x in v.items()}
        out["systems"][m]["per_question_mrr"] = v["mrr"]; out["systems"][m]["per_question_hit"] = v["hit"]
    for a, b in (("hybrid", "dense"), ("hybrid", "bm25"), ("dense", "bm25")):
        out["paired"][f"{a}-{b}"] = {k: paired_bootstrap(per[a][k], per[b][k]) for k in ("hit", "recall", "mrr")}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = score(a.experiment, a.split, a.allow_test)
    out = Path(a.out) if a.out else ROOT / "results" / "midproject" / f"retrieval_{a.split}_{a.experiment}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    for m, v in res["systems"].items():
        print(f"{m:7} Hit@5 {v['hit'][0]:.3f} [{v['hit'][1]:.3f},{v['hit'][2]:.3f}]  Recall@5 {v['recall'][0]:.3f}  MRR@5 {v['mrr'][0]:.3f} [{v['mrr'][1]:.3f},{v['mrr'][2]:.3f}]")
    for k, v in res["paired"].items():
        print(f"{k:14} dMRR {v['mrr'][0]:+.3f} [{v['mrr'][1]:+.3f},{v['mrr'][2]:+.3f}]  dHit {v['hit'][0]:+.3f} [{v['hit'][1]:+.3f},{v['hit'][2]:+.3f}]")
    print("n =", res["n"])
