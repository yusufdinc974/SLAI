"""Recompute descriptive and paired statistics from archived predictions only."""
import csv
import json
import math
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "results/mcq"
OUT = BASE / "stats"
OUT.mkdir(exist_ok=True)
questions = json.loads((ROOT / "benchmark/benchmark_150_multiple_choice.json").read_bytes())
ids = [q["question_id"] for q in questions]
gold = {q["question_id"]: q["correct_answer"] for q in questions}
assert len(gold) == len(ids) == 150
keep = np.array([not q["needs_manual_review"] for q in questions])
pred = {}


def write(name, rows):
    with (OUT / name).open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def mcnemar(w, l):
    n = w + l
    return min(1., 2 * sum(math.comb(n, k) for k in range(min(w, l)+1)) / 2**n)


for version, count in enumerate([450, 1050, 1800], 1):
    lines = (BASE / f"v{version}/answers.jsonl").read_bytes().splitlines()
    assert len(lines) == count
    for line in lines:
        row = json.loads(line)
        i, method = row["question_id"], row["method"]
        p = row["prediction"]
        assert row["expected"] == gold[i] and row["correct"] == (p == gold[i])
        key = f"v{version}_{method}"
        if version == 1:
            match = re.fullmatch(r"([ABCD])[.)]?", row["raw"].strip().upper().split("\n")[0].strip())
            pred.setdefault(key + "_first", {})[i] = match[1] if match else None
        if version == 3 and row["rotation"] > 0:
            key += f"_r{row['rotation']}"
        assert i not in pred.setdefault(key, {})
        pred[key][i] = p

assert all(set(a) == set(ids) for a in pred.values())
assert pred["v2_hybrid_rerank"] == pred["v3_H3"]
names = sorted(pred)
y = np.array([[int(pred[k][i] == gold[i]) for k in names] for i in ids])
stems, groups = np.unique([q["question"] for q in questions], return_inverse=True)
rng = np.random.default_rng(0)
draw = rng.integers(len(ids), size=(1000, len(ids)))
boot = y[draw].mean(axis=1)*100
# Resample whole stems and retain question weighting within each replicate.
cluster = rng.integers(len(stems), size=(1000, len(stems)))
sums = np.array([y[groups == g].sum(axis=0) for g in range(len(stems))])
cluster_boot = sums[cluster].sum(axis=1)*100 / np.bincount(groups)[cluster].sum(axis=1)[:, None]


def interval(a, b):
    lo, hi = np.percentile(a, [2.5, 97.5])
    cl, ch = np.percentile(b, [2.5, 97.5])
    return dict(low95=round(float(lo), 3), high95=round(float(hi), 3),
                stem_low95=round(float(cl), 3), stem_high95=round(float(ch), 3))


accuracy = []
for j,k in enumerate(names):
    accuracy.append(dict(method=k, correct=int(y[:,j].sum()), n=len(ids),
                         accuracy_pct=round(float(y[:,j].mean()*100), 3),
                         **interval(boot[:,j], cluster_boot[:,j]),
                         unflagged_correct=int(y[keep,j].sum()), unflagged_n=int(keep.sum())))
write("accuracy.csv", accuracy)

pairs = [
    ("v3_H3_avg", "v2_norag"), ("v3_H3", "v2_norag"),
    ("v3_H3_avg", "v3_H3"), ("v3_H5", "v3_H3"), ("v3_H10", "v3_H3"),
    ("v3_O3", "v3_H3"), ("v3_O3_avg", "v3_O3"),
    ("v2_hybrid_rerank", "v2_hybrid"), ("v2_dense_rerank", "v2_dense"),
    ("v2_hybrid_prompt", "v2_hybrid"), ("v2_hybrid", "v2_dense"),
    ("v2_hybrid", "v2_norag"), ("v2_dense", "v2_norag"), ("v2_bm25", "v2_norag"),
]
for suffix in ("", "_first"):
    for a,b in (("dense","bm25"), ("hybrid","bm25"), ("hybrid","dense")):
        pairs.append(("v1_"+a+suffix, "v1_"+b+suffix))

comparisons = []
for a,b in pairs:
    j,k = names.index(a),names.index(b)
    delta = y[:,j]-y[:,k]
    w,l = int((delta>0).sum()),int((delta<0).sum())
    comparisons.append(dict(method=a, reference=b, wins=w, losses=l,
                            delta_pp=round(float(delta.mean()*100), 3),
                            **interval(boot[:,j]-boot[:,k], cluster_boot[:,j]-cluster_boot[:,k]),
                            p=mcnemar(w,l), unflagged_delta_pp=round(float(delta[keep].mean()*100),3)))
adjusted = 0.
for rank,row in enumerate(sorted(comparisons, key=lambda x:x["p"])):
    adjusted = min(1.,max(adjusted, (len(pairs)-rank)*row["p"]))
    row["holm_p"] = round(adjusted, 7)
    row["p"] = round(row["p"], 7)
write("paired.csv", comparisons)

rotation = []
for i in ids:
    record = dict(question_id=i, expected=gold[i], norag=pred["v2_norag"][i])
    for method in ("H3","O3"):
        key = "v3_"+method
        choices = "".join(pred[key+s][i] for s in ("","_r1","_r2","_r3"))
        record[method] = choices
        record[method+"_stable"] = len(set(choices)) == 1
        record[method+"_avg"] = pred[key+"_avg"][i]
    rotation.append(record)
write("rotation.csv", rotation)
print(f"{len(ids)} items, {len(stems)} stems, {len(pairs)} contrasts")
