"""Print Team 14's frozen-test and development table from archived predictions."""
import json
import random
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parents[1]
def archive(name):
    raw = subprocess.check_output(['git','show','361f466:results/midproject/'+name], cwd=root)
    return list(map(json.loads,raw.splitlines()))

def score(rows):
    values = [r['judge'] for r in rows if r.get('judge') in (0,1)]
    if not values:
        return 'unavailable'
    rng = random.Random(0)
    draws = sorted(sum(rng.choice(values) for _ in values)*100/len(values) for _ in range(1000))
    return f'{sum(values)}/{len(values)} {100*sum(values)/len(values):.1f}% [{draws[25]:.1f}, {draws[974]:.1f}]'

dev = archive('answers_dev.jsonl')
dev.sort(key=lambda r:r['question_id'])
test = archive('answers_test.jsonl')
dev.extend(map(json.loads,(root/'results/hybrid39/answers.jsonl').read_bytes().splitlines()))
print('System | Frozen test | Development')
for system in ['norag','bm25','dense','hybrid','hybrid_rerank_fixed5']:
    print(system,*(score([r for r in rows if r['system']==system]) for rows in (test,dev)),sep=' | ')
from archived_metrics import compute
extra = compute()
print('Frozen retrieval | Hit@5 | Recall@5 | MRR@5 (95% intervals)')
for name, metrics in extra['test_retrieval_n76'].items():
    print(name, *[f'{v[0]:.3f} [{v[1]:.3f}, {v[2]:.3f}]' for v in metrics.values()], sep=' | ')
print('Development citation accuracy (95% intervals)')
for name, v in extra['dev_citation_n39'].items():
    print(name, f'{100*v[0]:.1f}% [{100*v[1]:.1f}, {100*v[2]:.1f}]')
