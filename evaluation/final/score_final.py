"""Final scoring on the frozen TEST split (CPU only).

Inputs : results/midproject/answers_test.jsonl  (S0-S3, judged)   made by evaluation.midproject.generate_and_judge
         results/midproject/answers_dev.jsonl   (S0-S3, judged)
         results/retrieval/<experiment>/runs.jsonl + data/chunks/<experiment>  (retrieval ranks)
Outputs: results/final/scores_final.json      all numbers (test + dev), paired tests, decision
         results/final/main_table.csv          one row per system (test)
         results/final/errors_test.csv         every wrong answer of every system with an automatic category
Run:     python -m evaluation.final.score_final
Rules (docs/eval_protocol_midproject.md, fixed before any RAG result):
  real difference in answer correctness = >= 5 percentage points AND 95% paired-bootstrap interval above 0 (McNemar p < 0.05)
  real difference in retrieval          = >= 0.08 MRR@5 AND interval above 0
"""
import csv, json, re, collections
from ..midproject.common import *
from ..midproject.score_midproject import RED, f1, loop_score, invented_law_number, classify_error, load
from ..midproject.eval_retrieval import score as retrieval_score

SYSTEMS = ["norag", "bm25", "dense", "hybrid"]
MIN_PP, MIN_MRR = 5.0, 0.08


def cited_ids(r):
    m = re.search(r"Kaynak:(.*)", r["answer"], flags=re.S)
    line = m.group(1) if m else ""
    return [pid for pid in r["passage_ids"] if pid in line]


def rag_error_category(r, q, P, hit_recall):
    a = r["answer"]
    if loop_score(a) >= 3:
        return "R4 repetition loop / no usable answer"
    if RED in a:
        return "R5 refused although the answer exists"
    hit, recall = hit_recall
    if hit == 0:
        return "R1 gold article not retrieved (Hit@5 = 0)"
    if recall < 1:
        return "R2 only part of the gold articles retrieved"
    return "R3 all gold articles retrieved, answer still judged wrong"


def per_question_retrieval(split, experiment=DEFAULT_EXPERIMENT):
    qs = load_questions(split); P = load_passages(experiment)
    runs = {}
    for line in (ROOT / "results" / "retrieval" / experiment / "runs.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line); runs[(r["question_id"], r["method"])] = r["results"][:5]
    out = {}
    for q in qs:
        gold = gold_refs(q)
        for m in ("bm25", "dense", "hybrid"):
            keys = [P[x["passage_id"]][:3] for x in runs[(q["question_id"], m)]]
            found = {k for k in keys if k in gold}
            out[(q["question_id"], m)] = (1.0 if found else 0.0, len(found) / len(gold))
    return out


def split_scores(split, P, Q):
    rows = [r for r in load(split) if r["system"] in SYSTEMS]
    by = {s: {} for s in SYSTEMS}
    for r in rows:
        by[r["system"]][r["question_id"]] = r
    ids = [i for i in sorted(by["norag"]) if Q[i]["answerable"] == "evet"]
    corr = {s: [float(by[s][i]["judge"]) for i in ids] for s in SYSTEMS if all(i in by[s] for i in ids)}
    res = {"n": len(ids), "question_ids": ids, "systems": {}, "paired": {}}
    for s in corr:
        d = {"correct": bootstrap_ci(corr[s]), "n_correct": int(sum(corr[s]))}
        if s != "norag":
            cit = []
            for i in ids:
                r = by[s][i]; gold = gold_refs(Q[i])
                cit.append(float(any(P[pid][:3] in gold for pid in cited_ids(r))))
            d["citation_accuracy"] = bootstrap_ci(cit)
        res["systems"][s] = d
    pairs = [("hybrid", "norag"), ("bm25", "norag"), ("dense", "norag"), ("hybrid", "dense"), ("hybrid", "bm25"), ("dense", "bm25")]
    for a, b in pairs:
        if a in corr and b in corr:
            m, lo, hi = paired_bootstrap(corr[a], corr[b])
            res["paired"][f"{a}-{b}"] = {"diff_pp": [m * 100, lo * 100, hi * 100], "mcnemar_p": mcnemar_exact(corr[a], corr[b]),
                                         "only_a_right": sum(1 for x, y in zip(corr[a], corr[b]) if x and not y),
                                         "only_b_right": sum(1 for x, y in zip(corr[a], corr[b]) if y and not x),
                                         "real": bool(m * 100 >= MIN_PP and lo > 0 and mcnemar_exact(corr[a], corr[b]) < 0.05)}
    un = [i for i in sorted(by["norag"]) if Q[i]["answerable"] != "evet"]
    res["unanswerable"] = {"n": len(un), "refused": {s: sum(1 for i in un if RED in by[s][i]["answer"]) for s in SYSTEMS if s != "norag" and all(i in by[s] for i in un)}}
    return res, by


def main():
    P = load_passages()
    Q = {q["question_id"]: q for q in load_questions(None, answerable_only=False)}
    out = {"protocol": "docs/eval_protocol_midproject.md", "min_pp": MIN_PP, "min_mrr": MIN_MRR}
    out["test"], by = split_scores("test", P, Q)
    out["dev"], _ = split_scores("dev", P, Q)
    for sp in ("test", "dev"):
        r = retrieval_score(DEFAULT_EXPERIMENT, sp, allow_test=True)
        out[sp]["retrieval"] = {m: {k: v[k] for k in ("hit", "recall", "mrr")} for m, v in r["systems"].items()}
        out[sp]["retrieval_paired"] = {k: {kk: list(vv) for kk, vv in v.items()} for k, v in r["paired"].items()}
        out[sp]["retrieval_paired_real_mrr"] = {k: bool(v["mrr"][0] >= MIN_MRR and v["mrr"][1] > 0) for k, v in r["paired"].items()}
    # diagnostics on test
    ids = out["test"]["question_ids"]
    diag = {}
    for s in SYSTEMS:
        m = collections.defaultdict(list)
        for i in ids:
            r = by[s][i]; q = Q[i]; gn = {n for _, _, n in gold_refs(q)}
            m["token_f1_diagnostic"].append(f1(r["answer"], q["reference_answer"]))
            m["invented_or_wrong_law_number"].append(float(invented_law_number(r["answer"])))
            m["repetition_loop"].append(float(loop_score(r["answer"]) >= 3))
            m["names_a_gold_article_number"].append(float(bool(set(re.findall(r"[Mm]adde\s*(\d+)", r["answer"])) & gn)))
        diag[s] = {k: bootstrap_ci(v) for k, v in m.items()}
    out["test"]["diagnostics"] = diag
    # errors (all systems, test)
    pq = per_question_retrieval("test")
    rows, cats = [], {s: collections.Counter() for s in SYSTEMS}
    for s in SYSTEMS:
        for i in ids:
            r = by[s][i]
            if r["judge"] == 1:
                continue
            q = Q[i]
            if s == "norag":
                cat = classify_error(r["answer"], q["reference_answer"], {n for _, _, n in gold_refs(q)})
            else:
                cat = rag_error_category(r, q, P, pq[(i, s)])
            cats[s][cat] += 1
            rows.append({"system": s, "question_id": i, "category": q.get("category", ""), "error_type_auto": cat,
                         "gold_refs": q["gold_refs"], "question": q["question"], "reference_answer": q["reference_answer"], "model_answer": r["answer"]})
    out["test"]["error_categories"] = {s: dict(sorted(c.items())) for s, c in cats.items()}
    out["test"]["n_errors"] = {s: sum(c.values()) for s, c in cats.items()}
    # what changed: baseline vs hybrid on the same questions
    hb = {i: (by["norag"][i]["judge"], by["hybrid"][i]["judge"]) for i in ids}
    out["test"]["baseline_vs_hybrid"] = {"both_wrong": sum(1 for a, b in hb.values() if not a and not b),
                                         "fixed_by_hybrid": sum(1 for a, b in hb.values() if not a and b),
                                         "broken_by_hybrid": sum(1 for a, b in hb.values() if a and not b),
                                         "both_right": sum(1 for a, b in hb.values() if a and b)}
    # per category accuracy
    percat = collections.defaultdict(lambda: collections.defaultdict(list))
    for i in ids:
        for s in SYSTEMS:
            percat[Q[i].get("category", "?")][s].append(by[s][i]["judge"])
    out["test"]["per_category"] = {c: {s: [sum(v), len(v)] for s, v in d.items()} for c, d in sorted(percat.items())}
    # decision on the research question (hybrid vs no retrieval)
    p = out["test"]["paired"]["hybrid-norag"]
    out["decision"] = {"question": "hybrid RAG vs no-RAG, same Qwen3-8B, test set", "diff_pp": p["diff_pp"], "mcnemar_p": p["mcnemar_p"],
                       "answer": "YES" if p["real"] else "NO"}
    d = ROOT / "results" / "final"; d.mkdir(parents=True, exist_ok=True)
    (d / "scores_final.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    with (d / "errors_test.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with (d / "main_table.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["system", "n", "correct_%", "ci_low_%", "ci_high_%", "citation_acc_%", "Hit@5", "Recall@5", "MRR@5", "MRR@5_ci_low", "MRR@5_ci_high"])
        for s in SYSTEMS:
            c = out["test"]["systems"][s]; rt = out["test"]["retrieval"].get(s)
            w.writerow([s, out["test"]["n"], *[round(100 * x, 1) for x in c["correct"]],
                        round(100 * c["citation_accuracy"][0], 1) if "citation_accuracy" in c else "",
                        round(rt["hit"][0], 3) if rt else "", round(rt["recall"][0], 3) if rt else "",
                        *([round(x, 3) for x in rt["mrr"]] if rt else ["", "", ""])])
    t = out["test"]
    print("TEST n =", t["n"])
    for s in SYSTEMS:
        c = t["systems"][s]; print("  %-7s correct %5.1f%% [%.1f, %.1f]  (%d/%d)" % (s, *[100 * x for x in c["correct"]], c["n_correct"], t["n"]),
                                  "citation %.1f%%" % (100 * c["citation_accuracy"][0]) if "citation_accuracy" in c else "")
    for k, v in t["paired"].items():
        print("  %-14s %+.1f pp [%+.1f, %+.1f]  McNemar p=%.4f  real=%s" % (k, *v["diff_pp"], v["mcnemar_p"], v["real"]))
    for m, v in t["retrieval"].items():
        print("  retrieval %-7s Hit@5 %.3f Recall@5 %.3f MRR@5 %.3f [%.3f, %.3f]" % (m, v["hit"][0], v["recall"][0], *v["mrr"]))
    print("  errors:", t["n_errors"]); print("  decision:", out["decision"])


if __name__ == "__main__":
    main()
