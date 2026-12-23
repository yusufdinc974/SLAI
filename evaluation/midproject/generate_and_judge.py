"""Generate answers for S0 (no RAG) and S1-S3 (BM25 / dense / hybrid RAG) with Qwen3-8B, then judge them.

Needs a GPU (4-bit Qwen3-8B). The test split is sealed: use --allow-test only for the final report.
Defaults read the repo files; every path can be overridden (used for the Colab run).

One command (Colab / any CUDA box), baseline on the frozen test set:
    python -m evaluation.midproject.generate_and_judge --split test --systems norag --allow-test
RAG systems on dev:
    python -m evaluation.midproject.generate_and_judge --split dev --systems norag,bm25,dense,hybrid
"""
import argparse, json, os, re, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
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


def run_batches(tok, model, torch, prompts, max_new):
    outs = []
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    res = {}
    for s in range(0, len(order), BATCH):
        idx = order[s:s + BATCH]
        gen_batch(tok, model, torch, prompts, idx, max_new, res)
        print(f"  batch {s // BATCH + 1}/{(len(order) + BATCH - 1) // BATCH}", flush=True)
    return [res[i] for i in range(len(prompts))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--systems", default="norag,bm25,dense,hybrid")
    ap.add_argument("--experiment", default="size_1000_overlap_100")
    ap.add_argument("--allow-test", action="store_true")
    ap.add_argument("--questions", default=str(ROOT / "data/answers/answers_120.json"))
    ap.add_argument("--split-file", default=str(ROOT / "data/eval/split_midproject.json"))
    ap.add_argument("--contexts", default=None, help="llm_contexts.json (default: results/retrieval/<experiment>/llm_contexts.json)")
    ap.add_argument("--reuse", default=None, help="jsonl with earlier answers (same prompt) to reuse, e.g. no-RAG answers")
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-judge", action="store_true")
    a = ap.parse_args()
    if a.split == "test" and not a.allow_test:
        raise SystemExit("test split is sealed for methods; pass --allow-test only for the final report (baseline allowed).")
    systems = a.systems.split(",")
    if a.split == "test" and any(s != "norag" for s in systems) and not os.environ.get("FINAL_REPORT"):
        raise SystemExit("RAG systems on test only in the final report (set FINAL_REPORT=1).")

    qs = json.loads(Path(a.questions).read_text(encoding="utf-8"))
    ids = set(json.loads(Path(a.split_file).read_text(encoding="utf-8"))[a.split])
    qs = [q for q in qs if q["question_id"] in ids]
    ctx_path = a.contexts or str(ROOT / "results/retrieval" / a.experiment / "llm_contexts.json")
    contexts = {c["question_id"]: c["methods"] for c in json.loads(Path(ctx_path).read_text(encoding="utf-8"))} if any(s != "norag" for s in systems) else {}
    out = Path(a.out or ROOT / "results/midproject" / f"answers_{a.split}.jsonl"); out.parent.mkdir(parents=True, exist_ok=True)

    rows = {}
    for src in [a.reuse, str(out)]:
        if src and Path(src).exists():
            for l in Path(src).read_text(encoding="utf-8").splitlines():
                if l.strip():
                    r = json.loads(l)
                    if r.get("split", a.split) == a.split and r["question_id"] in ids and (r.get("system") or ("norag" if r.get("rag") is False else None)):
                        r["system"] = r.get("system") or "norag"; r["split"] = a.split
                        rows[(r["system"], r["question_id"])] = r

    global run_batches
    if os.environ.get("DRY"):   # no-GPU dry run for testing the data handling only
        class _Tok:
            def apply_chat_template(self, msgs, **kw): return " | ".join(m["content"] for m in msgs)
        tok, model, torch = _Tok(), None, None
        run_batches = lambda tok, model, torch, prompts, max_new: ["EVET" if max_new == 4 else "dry answer" for _ in prompts]
    else:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        tok = AutoTokenizer.from_pretrained(MODEL, padding_side="left")
        model = AutoModelForCausalLM.from_pretrained(
            MODEL, device_map="auto",
            quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16))
        model.eval()

    t0 = time.time()
    for system in systems:
        todo = [q for q in qs if (system, q["question_id"]) not in rows]
        print(f"[{system}] {len(todo)} to generate, {len(qs) - len(todo)} reused", flush=True)
        if not todo:
            continue
        prompts = []
        for q in todo:
            ctx = contexts[q["question_id"]][system][:5] if system != "norag" else None
            prompts.append(tok.apply_chat_template(build_msgs(system, q["question"], ctx), tokenize=False, add_generation_prompt=True, enable_thinking=False))
        answers = run_batches(tok, model, torch, prompts, MAX_NEW_TOKENS)
        for q, ans in zip(todo, answers):
            ctx = contexts[q["question_id"]][system][:5] if system != "norag" else []
            rows[(system, q["question_id"])] = {"split": a.split, "system": system, "question_id": q["question_id"], "question": q["question"],
                                                "passage_ids": [p["passage_id"] for p in ctx], "answer": ans, "model": MODEL, "experiment": a.experiment}
        with out.open("w", encoding="utf-8") as f:
            for r in rows.values():
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[{system}] done, elapsed {time.time() - t0:.0f}s", flush=True)

    if not a.no_judge:
        ref = {q["question_id"]: q for q in qs}
        todo = [r for r in rows.values() if r["system"] in systems and "judge" not in r and ref[r["question_id"]]["answerable"] == "evet"]
        print(f"[judge] {len(todo)} answers", flush=True)
        prompts = [tok.apply_chat_template([{"role": "user", "content": JUDGE_TMPL.format(q=r["question"], ref=ref[r["question_id"]]["reference_answer"], ans=r["answer"][:1500])}],
                                           tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in todo]
        verdicts = run_batches(tok, model, torch, prompts, 4)
        for r, v in zip(todo, verdicts):
            r["judge_raw"] = v; r["judge"] = 1 if v.strip().upper().startswith("EVET") else 0
        with out.open("w", encoding="utf-8") as f:
            for r in rows.values():
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("DONE", f"{time.time() - t0:.0f}s", "->", out)


if __name__ == "__main__":
    main()
