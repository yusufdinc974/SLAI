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
from frozen_results import compute as frozen
from archived_metrics import compute
extra=compute()
results,_=frozen()
dev.extend(map(json.loads,(root/'results/hybrid39/answers.jsonl').read_bytes().splitlines()))
print('System | Frozen test | Development | Test gain vs no retrieval (pp)')
for name,d in results.items():
    a,l,h=d['accuracy']
    delta=d.get('vs_norag',{}).get('delta')
    print(name,f"{d['correct']}/76 {100*a:.1f}% [{100*l:.1f}, {100*h:.1f}]",
          score([r for r in dev if r['system']==name]),
          [round(100*x,1) for x in delta] if delta else 'baseline',sep=' | ')
    for metric in ('hit','recall','mrr','citation'):
        if metric in d:
            print(metric,*(round(x,4) for x in d[metric]))
