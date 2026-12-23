"""Create the frozen dev/test split of the 120 labelled questions.

Stratified by category: 4 dev + 8 test per category (10 categories -> 40 dev / 80 test).
Fixed seed, so the split is reproducible. Writes data/eval/split_midproject.json
(+ a sha256 of the test ids so any later change is detectable).

Run:  python -m evaluation.midproject.make_split
"""
import json, random, hashlib, collections
from pathlib import Path

SEED = 20261111
DEV_PER_CAT = 4
ROOT = Path(__file__).resolve().parents[2]
ANS = ROOT / "data" / "answers" / "answers_120.json"
OUT = ROOT / "data" / "eval" / "split_midproject.json"


def main():
    rows = json.loads(ANS.read_text(encoding="utf-8"))
    by_cat = collections.defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r["question_id"])
    rng = random.Random(SEED)
    dev, test = [], []
    for cat in sorted(by_cat):
        ids = sorted(by_cat[cat])
        rng.shuffle(ids)
        dev += ids[:DEV_PER_CAT]
        test += ids[DEV_PER_CAT:]
    dev, test = sorted(dev), sorted(test)
    assert not set(dev) & set(test) and len(dev) + len(test) == len(rows)
    ans = {r["question_id"]: r["answerable"] for r in rows}
    out = {
        "seed": SEED, "rule": "stratified by category, %d dev per category, rest test" % DEV_PER_CAT,
        "source": "data/answers/answers_120.json",
        "n_dev": len(dev), "n_test": len(test),
        "n_dev_answerable": sum(ans[i] == "evet" for i in dev), "n_test_answerable": sum(ans[i] == "evet" for i in test),
        "test_ids_sha256": hashlib.sha256(",".join(test).encode()).hexdigest(),
        "dev": dev, "test": test,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print({k: v for k, v in out.items() if k not in ("dev", "test")})


if __name__ == "__main__":
    main()
