"""Score the mid-project run (CPU only).

Reads results/midproject/answers_dev.jsonl and answers_test.jsonl (made by generate_and_judge.py) and writes
results/midproject/scores.json:
  * baseline (S0, no RAG) on the frozen TEST set: answer correctness with 95% bootstrap CI, diagnostics, error taxonomy
  * S0-S3 on DEV: answer correctness, citation accuracy, paired differences, McNemar
Run:  python -m evaluation.midproject.score_midproject
"""
import json, re, collections
from .common import *

RED = "Sağlanan mevzuat metninde bu sorunun cevabı bulunmamaktadır."


def norm_tokens(s):
    s = s.replace("İ", "i").replace("I", "ı").lower()
    return re.findall(r"[a-zçğıöşü0-9]+", s)


def f1(pred, gold):
    from collections import Counter
    a, b = Counter(norm_tokens(pred)), Counter(norm_tokens(gold))
    ov = sum((a & b).values())
    if not ov:
        return 0.0
    p, r = ov / sum(a.values()), ov / sum(b.values())
    return 2 * p * r / (p + r)


def loop_score(a):
    w = re.findall(r"\w+", a.lower())
    g = collections.Counter(tuple(w[i:i + 8]) for i in range(len(w) - 7))
    return max(g.values()) if g else 0


def invented_law_number(a):
    if [n for n in re.findall(r"\b(\d{4})\s*[Ss]ayılı", a) if n not in ("6331", "4857", "5510")]:
        return True
    m = re.search(r"(\d{4}) [Ss]ayılı İş Kanunu", a) or re.search(r"İş Kanunu[^.\n]{0,40}\b(\d{4}) [Ss]ayılı", a)
    return bool(m and m.group(1) != "4857")


def classify_error(ans, ref, gold_nums):
    """Priority order; automatic heuristics (documented in the report)."""
    if loop_score(ans) >= 3:
        return "E1 repetition loop / no usable answer"
    if invented_law_number(ans):
        return "E2 invented or wrong law / instrument number"
    cited = set(re.findall(r"[Mm]adde\s*(\d+)", ans))
    if cited and not (cited & gold_nums):
        return "E3 cites the wrong article"
    rn = set(re.findall(r"\d+", ref)); an = set(re.findall(r"\d+", ans))
    if rn and len(rn & an) / len(rn) < 0.5:
        return "E4 wrong or missing number / rule"
    return "E5 incomplete or too generic"


def load(split):
    p = ROOT / "results" / "midproject" / f"answers_{split}.jsonl"
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def main():
    P = load_passages()
    Q = {q["question_id"]: q for q in load_questions(None, answerable_only=False)}
    out = {}
    # ---------- baseline on test
    test = [r for r in load("test") if r["system"] == "norag" and Q[r["question_id"]]["answerable"] == "evet"]
    vals = [float(r["judge"]) for r in test]
    base = {"n": len(test), "correct": bootstrap_ci(vals)}
    m = collections.defaultdict(list)
    for r in test:
        q = Q[r["question_id"]]; gold_nums = {n for _, _, n in gold_refs(q)}
        cited = set(re.findall(r"[Mm]adde\s*(\d+)", r["answer"]))
        m["names_a_gold_article_number"].append(float(bool(cited & gold_nums)))
        m["token_f1_diagnostic"].append(f1(r["answer"], q["reference_answer"]))
        m["invented_or_wrong_law_number"].append(float(invented_law_number(r["answer"])))
        m["repetition_loop"].append(float(loop_score(r["answer"]) >= 3))
        m["cut_off_512"].append(float(r["answer"].rstrip()[-1:] not in ".!?)\"”*:"))
    base["diagnostics"] = {k: bootstrap_ci(v) for k, v in m.items()}
    out["baseline_test"] = base
    # ---------- error analysis on all answerable baseline answers (dev + test)
    allb = [r for sp in ("dev", "test") for r in load(sp) if r["system"] == "norag" and Q[r["question_id"]]["answerable"] == "evet"]
    errs = [r for r in allb if r["judge"] == 0]
    cats = collections.defaultdict(list)
    for r in errs:
        q = Q[r["question_id"]]
        cats[classify_error(r["answer"], q["reference_answer"], {n for _, _, n in gold_refs(q)})].append(r)
    out["errors"] = {"n_answerable": len(allb), "n_errors": len(errs),
                     "categories": {c: {"count": len(v), "examples": [{"question_id": x["question_id"], "split": x["split"], "question": x["question"],
                                                                       "answer": x["answer"][:600], "reference": Q[x["question_id"]]["reference_answer"][:400]} for x in v[:3]]}
                                    for c, v in sorted(cats.items())}}
    # ---------- dev: all systems
    dev = load("dev")
    by = {}
    for r in dev:
        by.setdefault(r["system"], {})[r["question_id"]] = r
    ids = [q for q in sorted(by["norag"]) if Q[q]["answerable"] == "evet"]
    devout = {"n": len(ids), "systems": {}}
    corr = {s: [float(by[s][i]["judge"]) for i in ids] for s in by}
    for s in by:
        d = {"correct": bootstrap_ci(corr[s])}
        if s != "norag":
            cit, ref_ok = [], 0
            for i in ids:
                r = by[s][i]; gold = gold_refs(Q[i])
                kaynak = re.search(r"Kaynak:(.*)", r["answer"], flags=re.S)
                line = kaynak.group(1) if kaynak else ""
                cited = [pid for pid in r["passage_ids"] if pid in line]
                cit.append(float(any(P[pid][:3] in gold for pid in cited)))
            d["citation_accuracy"] = bootstrap_ci(cit)
        devout["systems"][s] = d
    devout["paired"] = {}
    for s in ("bm25", "dense", "hybrid"):
        devout["paired"][f"{s}-norag"] = {"diff_pp": [x * 100 for x in paired_bootstrap(corr[s], corr["norag"])], "mcnemar_p": mcnemar_exact(corr[s], corr["norag"])}
    devout["paired"]["hybrid-dense"] = {"diff_pp": [x * 100 for x in paired_bootstrap(corr["hybrid"], corr["dense"])], "mcnemar_p": mcnemar_exact(corr["hybrid"], corr["dense"])}
    # unanswerable questions: do RAG systems refuse?
    un = [i for i in sorted(by["norag"]) if Q[i]["answerable"] != "evet"]
    devout["unanswerable"] = {i: {s: (RED in by[s][i]["answer"]) for s in by if s != "norag"} for i in un}
    out["dev"] = devout
    p = ROOT / "results" / "midproject" / "scores.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("baseline TEST correct: %.3f [%.3f, %.3f] (n=%d)" % (*base["correct"], base["n"]))
    for k, v in base["diagnostics"].items():
        print("  %-30s %.3f [%.3f, %.3f]" % (k, *v))
    print("errors:", {c: v["count"] for c, v in out["errors"]["categories"].items()}, "of", len(errs), "errors /", len(allb))
    for s, d in devout["systems"].items():
        print("DEV %-7s correct %.3f [%.3f, %.3f]" % (s, *d["correct"]), ("citation %.3f" % d["citation_accuracy"][0]) if "citation_accuracy" in d else "")
    for k, v in devout["paired"].items():
        print("DEV %-14s diff %+.1f pp [%+.1f, %+.1f]  McNemar p=%.3f" % (k, *v["diff_pp"], v["mcnemar_p"]))


if __name__ == "__main__":
    main()
