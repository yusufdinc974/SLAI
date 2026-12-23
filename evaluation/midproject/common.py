"""Shared helpers for the mid-project evaluation (loading, gold matching, bootstrap, McNemar)."""
import json, glob, random, math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPLIT_FILE = ROOT / "data" / "eval" / "split_midproject.json"
ANSWERS = ROOT / "data" / "answers" / "answers_120.json"
DEFAULT_EXPERIMENT = "size_1000_overlap_100"   # fixed in docs/eval_protocol_midproject.md


def load_questions(split=None, answerable_only=True):
    rows = json.loads(ANSWERS.read_text(encoding="utf-8"))
    if split:
        ids = set(json.loads(SPLIT_FILE.read_text(encoding="utf-8"))[split])
        rows = [r for r in rows if r["question_id"] in ids]
    if answerable_only:
        rows = [r for r in rows if r["answerable"] == "evet"]
    return rows


def gold_refs(row):
    """'docid:article:13;docid2:annex:4' -> {(docid, 'article', '13'), ...}"""
    out = set()
    for ref in row["gold_refs"].split(";"):
        if ref.strip():
            d, t, n = ref.strip().split(":")
            out.add((d, t, n))
    return out


def load_passages(experiment=DEFAULT_EXPERIMENT):
    """passage_id -> (document_id, section_type, section_number, text). Needs data/chunks (run document_processing first)."""
    P = {}
    for f in glob.glob(str(ROOT / "data" / "chunks" / experiment / "*.json")):
        d = json.loads(Path(f).read_text(encoding="utf-8"))
        for p in (d["passages"] if isinstance(d, dict) else d):
            P[p["passage_id"]] = (p["document_id"], p["section_type"], str(p["section_number"]), p.get("text", ""))
    return P


def bootstrap_ci(values, n=1000, seed=0):
    """Mean and 95% percentile bootstrap interval over questions."""
    rng = random.Random(seed); m = len(values)
    means = sorted(sum(values[rng.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return sum(values) / m, means[int(0.025 * n)], means[int(0.975 * n) - 1]


def paired_bootstrap(a, b, n=1000, seed=0):
    """Mean difference (a - b) and 95% interval, resampling questions jointly."""
    d = [x - y for x, y in zip(a, b)]
    return bootstrap_ci(d, n, seed)


def mcnemar_exact(a, b):
    """Two-sided exact McNemar p-value for paired binary outcomes a, b (lists of 0/1)."""
    n10 = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    n01 = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    n = n10 + n01
    if n == 0:
        return 1.0
    k = min(n10, n01)
    p = sum(math.comb(n, i) for i in range(0, k + 1)) / 2 ** n
    return min(1.0, 2 * p)
