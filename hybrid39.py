# Colab V3 | Hybrid dev39 | source 361f466 | run in the existing session
import base64, zlib, json, math, random, gc, zipfile
from pathlib import Path
from google.colab import files
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tqdm.auto import tqdm
MODEL = "Qwen/Qwen3-8B"
MAX_NEW_TOKENS = 512
BATCH = 8
RED = "Sağlanan mevzuat metninde bu sorunun cevabı bulunmamaktadır."

SYSTEM_NORAG = """Sen bir İş Sağlığı ve Güvenliği (İSG) mevzuat asistanısın. Türkçe yanıtla.
Soruyu kendi bilginle yanıtla. Dayandığın kanun veya yönetmeliği ve madde numarasını belirt.
Markdown (kalın yazı, başlık) kullanma."""

# Team prompt v2 (notebook "LLM Cevap Uretimi"), unchanged.
SYSTEM_RAG = """Sen bir İş Sağlığı ve Güvenliği (İSG) mevzuat asistanısın.
Sana mevzuat pasajları ve bir soru ya da olay anlatımı verilecek. Türkçe yanıtla.

Kurallar:
1. Hukuki dayanak olarak yalnızca verilen pasajları kullan. Pasajlarda olmayan bir kural, süre, ceza veya yükümlülük ekleme.
2. Soru bir olay ya da senaryo ise, pasajlardaki ilgili kuralları olaya uygulayarak cevapla. Önce hangi maddenin neden geçerli olduğunu, sonra sonucu yaz.
3. Pasajlar sorunun cevabı için gerekli kuralı hiç içermiyorsa cevabın tamamı yalnızca şu cümle olsun, başka hiçbir şey yazma (Kaynak satırı dahil): "Sağlanan mevzuat metninde bu sorunun cevabı bulunmamaktadır."
4. Soru belirli bir süre, sayı, oran veya miktar soruyorsa ve pasajlarda bu değer yoksa bunu açıkça belirt (örneğin "Pasajlarda belirli bir süre öngörülmemiştir.") ve pasajlarda yazanı ekle.
5. Pasajlar cevabın yalnızca bir kısmını içeriyorsa, bulunan kısmı yaz ve eksik kısmın pasajlarda olmadığını belirt.
6. Sadece cevabı destekleyen pasajlara atıf yap, ilgisiz pasajları kullanma.
7. Cevabın sonuna yeni bir satırda, yalnızca cevabı destekleyen pasajların Pasaj ID değerlerini şu biçimde yaz (köşeli parantez, madde numarası veya başlık kullanma):
Kaynak: id1, id2
8. Markdown (kalın yazı, başlık) kullanma.
9. Kanunun veya yönetmeliğin adını yalnızca pasajlarda geçiyorsa yaz, kendi bilginle ekleme. Bir pasajdaki bilgiyi, o pasajda adı geçmeyen bir kanuna veya yönetmeliğe atfetme.
10. Cümlenin öznesini (işveren, çalışan, kurul vb.) pasajdaki gibi koru, yükümlülüğü başka bir özneye kaydırma.
"""

JUDGE_TMPL = """Aşağıda bir soru, referans (doğru) cevap ve bir modelin cevabı var.
Modelin cevabı, referans cevaptaki temel bilgiyle (kural, sayı, süre, kapsam, kimin yükümlü olduğu) uyumluysa ve onu doğru biçimde içeriyorsa EVET yaz.
Cevap yanlışsa, temel bilgiyi içermiyorsa, referansla çelişiyorsa, alakasızsa, boşsa veya aynı cümleyi tekrar edip duruyorsa HAYIR yaz.
Sadece tek kelime yaz: EVET veya HAYIR.

Soru: {q}

Referans cevap: {ref}

Modelin cevabı: {ans}"""


def build_msgs(system, q, contexts):
    if system == "norag":
        return [{"role": "system", "content": SYSTEM_NORAG}, {"role": "user", "content": q}]
    ctx = "".join(f"\n[Pasaj ID: {p['passage_id']}]\n{p['text']}\n" for p in contexts)
    return [{"role": "system", "content": SYSTEM_RAG}, {"role": "user", "content": f"Bağlam:\n{ctx}\n\nSoru: {q}"}]


def gen_batch(tok, model, torch, prompts, idx, max_new, res):
    """Generate one batch; on a CUDA out-of-memory error (small GPUs such as a 15 GB T4) split the batch in two and retry."""
    enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to(model.device)
    try:
        with torch.no_grad():
            o = model.generate(**enc, max_new_tokens=max_new, do_sample=False)
    except torch.cuda.OutOfMemoryError:
        del enc
        torch.cuda.empty_cache()
        if len(idx) == 1:
            raise
        h = len(idx) // 2
        gen_batch(tok, model, torch, prompts, idx[:h], max_new, res)
        gen_batch(tok, model, torch, prompts, idx[h:], max_new, res)
        return
    for i, seq in zip(idx, o):
        res[i] = tok.decode(seq[enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()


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
DEV = json.loads(zlib.decompress(base64.b64decode("""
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
""")))
def dev39(model, tok, passages):
    assert 'qwen3-8b' in model.config._name_or_path.lower(), 'V3 Qwen3-8B gerekli'
    db = {p['passage_id']:p for p in passages}
    folder = Path('/content/hybrid39_fixed5')
    folder.mkdir(exist_ok=True)
    def save(name, value):
        path = folder / name
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(value, ensure_ascii=False), encoding='utf8')
        tmp.replace(path)
    def metrics(q, ids):
        gold = {s.strip() for s in q['gold'].split(';') if s.strip()}
        keys = [':'.join(str(db[i][k]) for k in ('document_id','section_type','section_number')) for i in ids]
        ranks = [j for j,key in enumerate(keys,1) if key in gold]
        return dict(hit=int(bool(ranks)), recall=len(set(keys)&gold)/len(gold),
                    mrr=1/ranks[0] if ranks else 0.)
    assert len(DEV)==len({q['id'] for q in DEV})==39
    assert all(i in db for q in DEV for i in q['ids']), 'V3 pasajları eksik. Yeniden indirme yapılmadı.'
    for q in DEV:
        assert abs(metrics(q,q['ids'])['mrr']-q['rr'])<1e-7, q['id']
    cache = folder/'order.json'
    if not cache.exists():
        name = 'BAAI/bge-reranker-v2-m3'
        rt = AutoTokenizer.from_pretrained(name, local_files_only=True)
        net = AutoModelForSequenceClassification.from_pretrained(name, local_files_only=True, torch_dtype=torch.float16).cuda().eval()
        order = {}
        with torch.inference_mode():
            for q in tqdm(DEV,desc='Reranker'):
                ids = q['ids']
                batch = rt([q['question']]*5,[db[i]['text'] for i in ids],padding=True,
                           truncation=True,max_length=1024,return_tensors='pt').to('cuda')
                scores = net(**batch).logits.flatten().float()
                assert len(scores)==5 and torch.isfinite(scores).all()
                order[q['id']] = sorted(ids,key=dict(zip(ids,scores.tolist())).get,reverse=True)
        del net, batch, scores, rt
        gc.collect()
        torch.cuda.empty_cache()
        save('order.json',order)
    order = json.loads(cache.read_bytes())
    rows = []
    for q in DEV:
        i = q['id']
        ids = order[i]
        assert sorted(ids)==sorted(q['ids'])
        row = dict(question_id=i,question=q['question'],system='hybrid_rerank_fixed5',split='dev',
                   model=MODEL,experiment='size_1000_overlap_100',passage_ids=ids,old_ids=q['ids'],
                   old_judge=q['old'],before=metrics(q,q['ids']),after=metrics(q,ids),reused=ids==q['ids'])
        if row['reused']:
            row.update(answer=q['previous'],judge=q['old'],judge_raw=q['verdict'])
        elif (folder/(i+'.json')).exists():
            row.update(json.loads((folder/(i+'.json')).read_bytes()))
        rows.append(row)
    refs = {q['id']:q['ref'] for q in DEV}
    def render(messages):
        return tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=False)
    def prompt(row, judge):
        if judge:
            return render([dict(role='user',content=JUDGE_TMPL.format(q=row['question'],
                ref=refs[row['question_id']],ans=row['answer'][:1500]))])
        return render(build_msgs('hybrid',row['question'],[db[i] for i in row['passage_ids']]))
    side = tok.padding_side
    tok.padding_side='left'
    try:
        for judge in (False,True):
            field = 'judge' if judge else 'answer'
            todo = [r for r in rows if field not in r]
            prompts = [prompt(r,judge) for r in todo]
            indices = sorted(range(len(todo)), key=lambda j:len(prompts[j]))
            for start in tqdm(range(0,len(todo),BATCH),desc=field):
                idx = indices[start:start+BATCH]
                res = {}
                gen_batch(tok,model,torch,prompts,idx,4 if judge else MAX_NEW_TOKENS,res)
                for j in idx:
                    r = todo[j]
                    if judge:
                        r.update(judge_raw=res[j],judge=int(res[j].strip().upper().startswith('EVET')))
                    else:
                        r['answer']=res[j]
                    save(r['question_id']+'.json',{k:r[k] for k in ('answer','judge','judge_raw') if k in r})
    finally:
        tok.padding_side=side
    old = [r['old_judge'] for r in rows]
    new = [r['judge'] for r in rows]
    summary = dict(n=len(rows),old_correct=sum(old),new_correct=sum(new),reused=sum(r['reused'] for r in rows),
                   accuracy_ci=bootstrap_ci(new),delta_ci=paired_bootstrap(new,old),p=mcnemar_exact(new,old))
    for k in ('hit','recall','mrr'):
        a,b = ([r[stage][k] for r in rows] for stage in ('after','before'))
        summary[k]=dict(old=sum(b)/39,new=sum(a)/39,delta_ci=paired_bootstrap(a,b))
    print(json.dumps(summary,indent=2))
    result = folder.with_suffix('.zip')
    with zipfile.ZipFile(result,'w',zipfile.ZIP_DEFLATED) as z:
        z.writestr('summary.json',json.dumps(summary,indent=2))
        z.writestr('answers.jsonl',''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    files.download(str(result))

if not all(k in globals() for k in ('model','tok','passages')):
    raise RuntimeError('V3 oturumunda model, tok ve passages gerekli. İndirme başlatılmadı.')
dev39(model,tok,passages)
