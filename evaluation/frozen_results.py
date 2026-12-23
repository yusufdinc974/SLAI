"""Recompute the frozen split table and paired effects from archived labels."""
from archived_metrics import ROOT, archive, ci
import json, math, re, collections, csv
folder=ROOT/'results/frozen76'

# Error rules from the midproject scorer, 361f466.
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


def rows(data):
    return list(map(json.loads,data.splitlines()))

def compare(a,b):
    diff=[x-y for x,y in zip(a,b)]
    w,l=diff.count(1),diff.count(-1)
    n=w+l
    return dict(wins=w,losses=l,delta=ci(diff),p=min(1,2*sum(math.comb(n,k) for k in range(min(w,l)+1))/2**n))

def compute():
    test=set(json.loads(archive('data/eval/split_midproject.json'))['test'])
    qs={q['question_id']:q for q in json.loads(archive('data/answers/answers_120.json')) if q['question_id'] in test and q['answerable']=='evet'}
    assert len(qs)==76
    methods=['norag','bm25','dense','hybrid','hybrid_rerank_fixed5']
    data=rows((folder/'answers_test.jsonl').read_bytes())
    assert len(data)==304
    data+=[r for r in rows(archive('results/midproject/answers_test.jsonl')) if r['question_id'] in qs and r['system']=='norag']
    lookup={(r['system'],r['question_id']):r for r in data}
    assert len(lookup)==len(data)==380
    ctx={r['question_id']:r['methods'] for r in json.loads(archive('results/retrieval/size_1000_overlap_100/llm_contexts.json'))}
    summary=json.loads((folder/'summary.json').read_bytes())
    errors=[]
    vectors={}
    result={}
    for m in methods:
        records=[lookup[m,i] for i in qs]
        for r in records:
            i=r['question_id']
            q=qs[i]
            assert r['split']=='test' and r['question']==q['question']
            assert r['judge']==int(r['judge_raw'].strip().upper().startswith('EVET'))
            if m!='norag':
                key='hybrid' if m==methods[-1] else m
                ids=[p['passage_id'] for p in ctx[i][key]]
                assert sorted(ids)==sorted(r['passage_ids']) if m==methods[-1] else ids==r['passage_ids']
            if not r['judge']:
                nums={s.split(':')[-1] for s in q['gold_refs'].split(';') if s.strip()}
                errors.append(dict(system=m,question_id=i,category=classify_error(r['answer'],q['reference_answer'],nums)))
        v=vectors[m]=[r['judge'] for r in records]
        metrics=['accuracy'] if m=='norag' else ['accuracy','hit','recall','mrr','citation']
        d=result[m]={k:ci(v if k=='accuracy' else [r[k] for r in records]) for k in metrics}
        assert all(d[k]==summary[m][k] for k in metrics) and sum(v)==summary[m]['correct']
        d['correct']=sum(v)
        for b in ['norag']+(['dense'] if m=='hybrid' else ['hybrid'] if m==methods[-1] else []):
            if m==b:continue
            stats=d['vs_'+b]=compare(v,vectors[b])
            assert stats['delta']==summary[m]['delta_vs_'+b] and stats['p']==summary[m]['p_vs_'+b]
        d['errors']=dict(collections.Counter(r['category'][:2] for r in errors if r['system']==m))
    rr=[lookup[methods[-1],i]['mrr']-lookup['hybrid',i]['mrr'] for i in qs]
    result[methods[-1]]['mrr_delta']=ci(rr)
    return result,errors

if __name__=='__main__':
    d,e=compute()
    with (folder/'errors.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(e[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(e)
    for k,v in d.items():
        print(k,v['correct'],v['errors'],v.get('vs_norag'),v.get('mrr_delta'))
