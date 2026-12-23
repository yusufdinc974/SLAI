"""Score archived rankings and saved citations only. No model or retrieval calls."""
import json, subprocess, re, hashlib, random
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
def archive(path):
    try:
        return (ROOT/path).read_bytes()
    except OSError:
        # A checkout can contain offline OneDrive placeholders.
        if not (ROOT/'.git').exists():
            raise
        return subprocess.check_output(['git','show','HEAD:'+path],cwd=ROOT)
def ci(v):
    rng=random.Random(0)
    b=sorted(sum(rng.choice(v) for _ in v)/len(v) for _ in range(1000))
    return [sum(v)/len(v),b[25],b[974]]

def compute():
    split=json.loads(archive('data/eval/split_midproject.json'))
    gold={x['question_id']:{s.strip() for s in x['gold_refs'].split(';') if s.strip()} for x in json.loads(archive('data/answers/answers_120.json')) if x['answerable']=='evet'}
    docs={s.split(':')[0] for g in gold.values() for s in g}
    # Recreate the chunker's document/index lookup for the fixed 2,267-passage corpus.
    lookup={hashlib.sha256(f'{d}_size_1000_overlap_100_{j}'.encode()).hexdigest()[:20]:d for d in docs for j in range(2267)}
    def article(p):
        m=p['section_marker'] or ''
        kind=next((t for prefix,t in [(r'GEÇİCİ\s+MADDE','temporary_article'),(r'EK\s+MADDE','additional_article'),('MADDE','article'),('EK','annex')] if re.match(prefix,m,re.I)),'intro')
        number=re.search(r'\d+',m)
        return ':'.join([lookup[p['passage_id']],kind,number[0] if number else 'None'])
    contexts={x['question_id']:x['methods'] for x in json.loads(archive('results/retrieval/size_1000_overlap_100/llm_contexts.json')) if x['question_id'] in gold}
    keys={p['passage_id']:article(p) for c in contexts.values() for ps in c.values() for p in ps}
    runs={(r['question_id'],r['method']):[p['passage_id'] for p in r['results']] for r in map(json.loads,archive('results/retrieval/size_1000_overlap_100/runs.jsonl').splitlines())}
    scores=json.loads(archive('results/midproject/scores.json'))
    prev=json.loads(archive('results/midproject/retrieval_dev_size_1000_overlap_100.json'))
    dev=sorted(set(split['dev'])&gold.keys())
    test=sorted(set(split['test'])&gold.keys())
    assert len(dev)==39 and len(test)==76 and not set(dev)&set(test)
    out={}
    for method in ['bm25','dense','hybrid']:
        def metrics(i):
            ids=[p['passage_id'] for p in contexts[i][method]]
            assert len(ids)==5 and ids==runs[i,method]
            a=[keys[p] for p in ids]
            match=set(a)&gold[i]
            return [int(bool(match)),len(match)/len(gold[i]),next((1/j for j,s in enumerate(a,1) if s in match),0)]
        for i,values in zip(prev['question_ids'],zip(prev['systems'][method]['per_question_hit'],prev['systems'][method]['per_question_mrr'])):
            assert tuple(metrics(i)[::2])==values
        assert abs(ci([metrics(i)[1] for i in dev])[0]-prev['systems'][method]['recall'][0])<1e-7
        out[method]={name:ci([metrics(i)[j] for i in test]) for j,name in enumerate(['hit','recall','mrr'])}
    rows=list(map(json.loads,archive('results/midproject/answers_dev.jsonl').splitlines()))
    rows+=list(map(json.loads,(ROOT/'results/hybrid39/answers.jsonl').read_bytes().splitlines()))
    def citation(r):
        m=re.search(r'Kaynak:(.*)',r['answer'],re.S)
        return int(any(keys[p] in gold[r['question_id']] for p in r['passage_ids'] if m and p in m[1]))
    for r in map(json.loads,(ROOT/'results/frozen76/answers_test.jsonl').read_bytes().splitlines()):
        i=r['question_id']
        a=[keys[p] for p in r['passage_ids']]
        assert len(a)==5 and citation(r)==r['citation']
        assert len(set(a)&gold[i])/len(gold[i])==r['recall']
        assert int(bool(set(a)&gold[i]))==r['hit']
        assert next((1/j for j,k in enumerate(a,1) if k in gold[i]),0)==r['mrr']
    cit={}
    for method in [*out,'hybrid_rerank_fixed5']:
        selected={r['question_id']:r for r in rows if r['system']==method}
        cit[method]=ci([citation(selected[i]) for i in dev])
        if method in out:
            assert cit[method]==scores['dev']['systems'][method]['citation_accuracy']
    return dict(test_retrieval_n76=out,dev_citation_n39=cit)
if __name__=='__main__':
    print(json.dumps(compute(),indent=2))
