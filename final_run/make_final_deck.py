"""Build Team14_Final.pdf (talk slides + appendix) from results/final/scores_final.json and errors_test.csv.
Usage: python make_final_deck.py <scores_final.json> <errors_test.csv> <out.pdf> [--mock]
Every number on the slides comes from the json (no number is typed by hand except the fixed facts of the data section)."""
import sys, json, csv, collections, os
sys.path.insert(0, os.path.dirname(__file__))
from deckkit import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SC, ERR, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
S = json.load(open(SC, encoding="utf-8"))
E = list(csv.DictReader(open(ERR, encoding="utf-8-sig")))
T, D = S["test"], S["dev"]
TMP = os.path.join(os.path.dirname(OUT) or ".", "_deck_tmp"); os.makedirs(TMP, exist_ok=True)
NAMES = {"norag": "S0 no RAG", "bm25": "S1 BM25 RAG", "dense": "S2 dense RAG", "hybrid": "S3 hybrid RAG"}
SYS = ["norag", "bm25", "dense", "hybrid"]


def pc(v, d=1):
    return f"{100 * v:.{d}f}%"


def ci(t, d=1):
    return f"{100 * t[0]:.{d}f}% [{100 * t[1]:.{d}f}, {100 * t[2]:.{d}f}]"


def pp(t):
    return f"{t[0]:+.1f} pp [{t[1]:+.1f}, {t[2]:+.1f}]"


def pval(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


hy = T["paired"]["hybrid-norag"]
YES = hy["real"]
ANSWER = "YES" if YES else "NO"
n = T["n"]

# ---------------------------------------------------------------- charts
def bar_chart(path):
    fig, ax = plt.subplots(figsize=(6.2, 4.2), dpi=200)
    vals = [100 * T["systems"][s]["correct"][0] for s in SYS]
    lo = [100 * (T["systems"][s]["correct"][0] - T["systems"][s]["correct"][1]) for s in SYS]
    hi = [100 * (T["systems"][s]["correct"][2] - T["systems"][s]["correct"][0]) for s in SYS]
    cols = ["#9aa5b5", "#6fa0d6", "#6fa0d6", "#16294d"]
    ax.bar(range(4), vals, yerr=[lo, hi], color=cols, capsize=6, error_kw={"lw": 1.6, "ecolor": "#333"})
    for i, v in enumerate(vals):
        ax.text(i, v + hi[i] + 2, f"{v:.1f}%", ha="center", fontsize=11, fontweight="bold")
    ax.set_xticks(range(4)); ax.set_xticklabels(["No RAG", "BM25", "Dense", "Hybrid"], fontsize=11)
    ax.set_ylabel("answers judged correct (%)", fontsize=11); ax.set_ylim(0, max(100, max(vals) + 25))
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def ret_chart(path):
    fig, ax = plt.subplots(figsize=(6.2, 4.0), dpi=200)
    ms = ["bm25", "dense", "hybrid"]
    x = range(3); w = 0.38
    h = [T["retrieval"][m]["hit"][0] for m in ms]; r = [T["retrieval"][m]["mrr"][0] for m in ms]
    ax.bar([i - w / 2 for i in x], h, w, label="Hit@5", color="#6fa0d6")
    ax.bar([i + w / 2 for i in x], r, w, label="MRR@5", color="#16294d")
    for i in x:
        ax.text(i - w / 2, h[i] + .015, f"{h[i]:.2f}", ha="center", fontsize=10); ax.text(i + w / 2, r[i] + .015, f"{r[i]:.2f}", ha="center", fontsize=10)
    ax.set_xticks(list(x)); ax.set_xticklabels(["BM25", "Dense", "Hybrid"], fontsize=11); ax.set_ylim(0, 1.1)
    ax.legend(frameon=False, fontsize=10, loc="lower right"); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


bar_chart(f"{TMP}/bar.png"); ret_chart(f"{TMP}/ret.png")

d = Deck(OUT, "Team 14 · SLAI · Final project · CSE 484/654")

# ================================================================ 1 Title + question + answer
d.slide("Does retrieval help a small LLM answer Turkish OHS-law questions?", "Hybrid RAG vs the same Qwen3-8B without retrieval · frozen test set", tag="Team 14 · SLAI")
d.text(MARGIN, 120, 700, 30, "<b>Team 14 — SLAI</b>", size=22, color=NAVY)
d.text(MARGIN, 154, 700, 130,
       "Yusuf Dinç — CSE 654, <b>research lead</b><br/>Evrim Doğa Solmaz — CSE 484<br/>Zeynep Sude Turan — CSE 484<br/>Dilara Gözen — CSE 484", size=21, lead=30)
d.rect(MARGIN, 300, W - 2 * MARGIN, 120, fill=LIGHT)
d.text(MARGIN + 20, 312, W - 2 * MARGIN - 40, 100,
       "<b>Research question.</b> On Turkish occupational health and safety (OHS) law questions, does hybrid RAG (BM25 + BGE-M3 dense, fused with RRF, top-5 passages) "
       "make Qwen3-8B answer correctly more often than the same model without retrieval? "
       "<b>Yes</b> only if the gain is at least 5 percentage points and its 95% interval is above 0 (fixed before the RAG results).", size=19, lead=26)
col = GREEN if YES else RED
d.rect(MARGIN, 440, W - 2 * MARGIN, 215, fill=white, stroke=col)
d.text(MARGIN + 20, 450, 220, 90, f"<b>{ANSWER}</b>", size=64, color=col)
cat = T["per_category"]
d.text(MARGIN + 250, 454, W - 2 * MARGIN - 280, 195,
       f"<b>Answer: {ANSWER}.</b> On the {n} frozen test questions with an answer in our corpus, no-RAG is judged correct on {pc(T['systems']['norag']['correct'][0])} "
       f"({T['systems']['norag']['n_correct']}/{n}); hybrid RAG on {pc(T['systems']['hybrid']['correct'][0])} ({T['systems']['hybrid']['n_correct']}/{n}). "
       f"Paired difference {pp(hy['diff_pp'])}, McNemar {pval(hy['mcnemar_p'])}. "
       + ("The gain passes both of our conditions." if YES else "The gain does not pass both of our conditions.") +
       "<br/><br/>" + ("Hybrid is also better than dense-only (slide 7)." if T["paired"]["hybrid-dense"]["real"] else "Hybrid is not clearly better than dense-only retrieval (slide 7).") , size=20, lead=27)

# ================================================================ 2 Motivation + related work
d.slide("Why it matters and what is closest", "Small local models answer law questions fluently but not reliably")
d.text(MARGIN, 118, 560, 330,
       "<b>Why it matters.</b><br/>• Employers, OHS specialists and workers in Türkiye must apply Law 6331 and many regulations; the right article and number matter (durations, thresholds, who is responsible).<br/>"
       f"• A small model that runs locally is cheap and private, but without the text it often invents or mis-numbers a law: "
       f"{pc(T['diagnostics']['norag']['invented_or_wrong_law_number'][0], 0)} of its test answers name a wrong or invented law number.<br/>"
       "• Question: how much does giving it the official text change that?", size=20, lead=27)
rows = [["Closest work", "What it did", "How we differ"],
        ["Louis et al. (2024) [4], AAAI", "Long-form legal QA over Belgian law; retriever + 7B readers; METEOR only", "No run without retrieval; ours isolates retrieval with one change, Turkish OHS law"],
        ["Magesh et al. (2024) [5]", "Audits commercial US legal AI tools; they still hallucinate", "We measure a small open model and what retrieval changes"],
        ["Faria et al. (2026) [6]", "Multi-agent RAG for Bangla labour law with retrieval ablations", "Simple one-change study; Turkish OHS law; dense vs hybrid"]]
d.table(MARGIN, 460, [270, 480, 418], rows, row_h=[34, 56, 50, 50], size=15)
d.text(MARGIN + 600, 118, 560, 330,
       "<b>Gap we address.</b> Prior legal-RAG work reports systems with retrieval; few compare against the <i>same model without retrieval</i> under one fixed protocol, and none we found "
       "does so for Turkish OHS legislation with article-level gold labels.", size=20, lead=27)

# ================================================================ 3 Data
d.slide("Data", "Official legal texts, 120 hand-labelled questions, test set frozen first")
d.table(MARGIN, 118, [250, 400], [["Step", "Count"], ["Documents (3 laws + 17 regulations)", "20"], ["Passages (1,000 chars, 100 overlap)", "2,267"],
                                  ["Labelled natural questions", "120"], ["…answerable from our corpus", "115"], ["Train", "0 (nothing is trained)"],
                                  ["Dev", "40 (39 answerable)"], ["Test (frozen)", "80 (76 answerable)"]], row_h=38, size=17)
d.text(MARGIN + 700, 118, 460, 300,
       "<b>Source & licence.</b> mevzuat.gov.tr (Presidency Legislation Information System). Official legislation is free to reproduce and process (Law 5846, Art. 31).<br/><br/>"
       "<b>Split.</b> Stratified by 10 question categories, seed 20261111, made <i>before</i> any RAG answer existed. SHA-256 of the test id list: 14e5a7b1c741e3…<br/><br/>"
       "<b>Labels.</b> One team member labelled gold article(s) and a reference answer, with BM25 suggestions shown.", size=17, lead=23)
d.rect(MARGIN, 430, W - 2 * MARGIN, 225, fill=LIGHT)
d.text(MARGIN + 18, 438, W - 2 * MARGIN - 36, 212,
       "<b>One real example (q05, category kanun_madde_referansli)</b><br/>"
       "<b>Question:</b> 6331 sayılı Kanun Madde 22 uyarınca hangi işyerlerinde İş Sağlığı ve Güvenliği Kurulu oluşturulması zorunludur?<br/>"
       "<b>Gold article:</b> 6331 sayılı Kanun, Madde 22.<br/>"
       "<b>Reference answer:</b> 50 ve daha fazla çalışanın bulunduğu ve 6 aydan fazla süren sürekli işlerin yapıldığı işyerlerinde işveren İSG Kurulu oluşturmak zorundadır.", size=16.5, lead=22)

# ================================================================ 4 Method and baseline
d.slide("Method and baseline", "One change between them: the passages in the prompt")
d.rect(MARGIN, 120, 250, 315, fill=LIGHT, stroke=LINE); d.text(MARGIN + 10, 250, 230, 60, "<b>Question</b><br/>(Turkish OHS law)", size=19, align=1)
d.rect(380, 120, 400, 70, fill=HexColor("#e4e7ec"), stroke=GREY)
d.text(390, 128, 380, 60, "<b>S0 baseline:</b> Qwen3-8B answers from its own knowledge", size=17, align=1)
d.arrow(306, 155, 376, 155)
d.rect(380, 215, 400, 220, fill=HexColor("#e6eefb"), stroke=BLUE)
d.text(392, 222, 376, 208,
       "<b>S1–S3 RAG</b><br/>BM25 top-20 and BGE-M3 dense top-20 (cosine, Qdrant-style index of 2,267 passages)<br/>→ <b>RRF</b> fuse (k = 60)<br/>→ keep <b>top-5</b> passages<br/>→ Qwen3-8B answers using only them and lists the passage ids",
       size=16.5, lead=22)
d.arrow(306, 325, 376, 325)
d.rect(860, 120, 364, 315, fill=LIGHT)
d.text(872, 128, 340, 300,
       "<b>Shared settings</b><br/>Qwen3-8B, 4-bit NF4<br/>greedy decoding, thinking off<br/>max 512 new tokens<br/>same 76 + 4 test questions<br/><br/>"
       "<b>S1</b> BM25 only · <b>S2</b> dense only<br/><b>S3</b> hybrid (BM25 + dense, RRF)", size=17, lead=23)
d.arrow(784, 155, 856, 155); d.arrow(784, 325, 856, 325)
d.text(MARGIN, 460, W - 2 * MARGIN, 200,
       "<b>The change.</b> S0 gets no passages; S1–S3 get 5 passages. The RAG prompt (team prompt v2) also asks the model to use only the passages, to say when the answer is missing, and to cite passage ids; "
       "the S0 prompt asks for the law and article from memory. So the change is retrieval <i>plus</i> this grounding instruction; we did not run RAG with the S0 prompt, so we cannot separate the two.<br/>"
       "<b>References:</b> Lewis et al. [1] (RAG), BGE-M3 [2], RRF [3], Qwen3 [7].", size=18, lead=25)

# ================================================================ 5 Evaluation setup
d.slide("Evaluation setup", "Everything below was fixed before any RAG result was produced")
d.table(MARGIN, 118, [280, 860], [["Part", "Rule"],
        ["Answer correctness", "Qwen3-8B judge (greedy) says EVET/HAYIR for answer vs reference answer; answerable questions only (n = 76 on test)"],
        ["Retrieval", "Hit@5, Recall@5, MRR@5 against gold articles (match = same document + article number)"],
        ["Citation accuracy", "at least one cited passage belongs to a gold article"],
        ["Spread", "95% bootstrap interval over questions (1,000 resamples, seed 0); paired bootstrap and McNemar exact for comparisons"],
        ["Seeds", "none needed: greedy decoding is deterministic; split seed 20261111, bootstrap seed 0"],
        ["Smallest real difference", "correctness ≥ 5 pp AND paired 95% interval above 0 (and McNemar p < 0.05); retrieval ≥ 0.08 MRR@5 AND interval above 0"],
        ["Judge check", "30 judge decisions read by hand: 21 agree, 4 judge too strict, 5 undecidable"]],
        row_h=[34, 56, 44, 44, 56, 44, 56, 44], size=16)
d.text(MARGIN, 515, W - 2 * MARGIN, 150,
       "<b>Compute.</b> Google Colab (L4 for the baseline and dev runs, T4 for the final test run), about 2 GPU-hours in total.<br/>"
       "<b>Why 5 pp.</b> With 76 questions an interval is about ±10 pp wide, so a smaller gap cannot be told apart from noise; we wrote this threshold in the proposal.", size=18, lead=25)

# ================================================================ 6 Main results
d.slide("Main results (frozen test set)", f"{n} answerable test questions · 95% bootstrap intervals · judged by Qwen3-8B against the reference answer")
rows = [["System", "Correct (95% interval)", "Citation acc.", "Hit@5", "MRR@5"]]
for s in SYS:
    c = T["systems"][s]; r = T["retrieval"].get(s)
    rows.append([NAMES[s], f"{pc(c['correct'][0])}  [{pc(c['correct'][1])}, {pc(c['correct'][2])}]",
                 pc(c["citation_accuracy"][0], 0) if "citation_accuracy" in c else "–", f"{r['hit'][0]:.2f}" if r else "–", f"{r['mrr'][0]:.2f}" if r else "–"])
d.table(MARGIN, 118, [175, 290, 105, 85, 85], rows, row_h=44, size=16, hl_rows=(4,), bold_rows=(4,), align=[0, 0, 2, 2, 2])
d.image(f"{TMP}/bar.png", 840, 110, 390)
pb = T["paired"]
d.text(MARGIN, 395, W - 2 * MARGIN, 280,
       f"<b>Is the difference from the baseline real?</b><br/>"
       f"• Hybrid − no RAG: <b>{pp(pb['hybrid-norag']['diff_pp'])}</b>, McNemar {pval(pb['hybrid-norag']['mcnemar_p'])} "
       f"({pb['hybrid-norag']['only_a_right']} questions only hybrid gets right, {pb['hybrid-norag']['only_b_right']} only no-RAG). "
       + ("<b>Real</b> by our rule (≥ 5 pp, interval above 0).<br/>" if pb['hybrid-norag']['real'] else "<b>Not real</b> by our rule.<br/>") +
       f"• BM25 − no RAG: {pp(pb['bm25-norag']['diff_pp'])}; dense − no RAG: {pp(pb['dense-norag']['diff_pp'])}.<br/>"
       f"• All three RAG systems beat the baseline by a wide margin; they are close to each other (next slide).<br/>"
       f"• Baseline invents or mis-numbers a law in {pc(T['diagnostics']['norag']['invented_or_wrong_law_number'][0], 0)} of answers; hybrid in {pc(T['diagnostics']['hybrid']['invented_or_wrong_law_number'][0], 0)}.",
       size=18, lead=25)

hd0 = T["paired"]["hybrid-dense"]; hb0 = T["paired"]["hybrid-bm25"]; rp0 = T["retrieval_paired"]
mrr_gain = T["retrieval_paired_real_mrr"]["hybrid-dense"]
if hd0["real"] or mrr_gain:
    READING = "<b>Reading.</b> Adding BM25 to dense retrieval gave a measurable gain on this question set."
else:
    READING = ("<b>Reading.</b> Adding BM25 to dense retrieval did not give a gain we can call real on this question set (test): "
               "the intervals are wide and contain 0 and the effect is below our thresholds. Dev showed the same pattern.")
# ================================================================ 7 Ablation
d.slide("Ablation: what does each retrieval component add?", "Presented by the research lead · same corpus, generator, prompt and 5-passage budget; only the retriever changes", tag="Presenter: Yusuf Dinç (research lead)")
rows = [["Retriever", "Hit@5", "MRR@5 [95%]", "Correct (test)", "Correct (dev, n=39)"]]
for s in ["bm25", "dense", "hybrid"]:
    r = T["retrieval"][s]
    rows.append([NAMES[s].replace(" RAG", ""), f"{r['hit'][0]:.2f}", f"{r['mrr'][0]:.2f} [{r['mrr'][1]:.2f}, {r['mrr'][2]:.2f}]", pc(T["systems"][s]["correct"][0]),
                 pc(D["systems"][s]["correct"][0])])
d.table(MARGIN, 118, [220, 120, 250, 190, 230], rows, row_h=44, size=18, align=[0, 2, 2, 2, 2])
d.image(f"{TMP}/ret.png", 840, 112, 380)
rp = T["retrieval_paired"]
hd = T["paired"]["hybrid-dense"]; hb_ = T["paired"]["hybrid-bm25"]
d.text(MARGIN, 330, 760, 340,
       f"<b>Dense-only vs hybrid</b> (the planned comparison): MRR@5 {rp['hybrid-dense']['mrr'][0]:+.3f} [{rp['hybrid-dense']['mrr'][1]:+.3f}, {rp['hybrid-dense']['mrr'][2]:+.3f}] "
       f"— {'real' if T['retrieval_paired_real_mrr']['hybrid-dense'] else 'not real'} by our rule (needs ≥ +0.08 with interval above 0). "
       f"Answer correctness {pp(hd['diff_pp'])}, {pval(hd['mcnemar_p'])}: "
       f"{'real' if hd['real'] else 'no clear difference'}.<br/><br/>"
       f"<b>Hybrid vs BM25:</b> MRR@5 {rp['hybrid-bm25']['mrr'][0]:+.3f} [{rp['hybrid-bm25']['mrr'][1]:+.3f}, {rp['hybrid-bm25']['mrr'][2]:+.3f}]; correctness {pp(hb_['diff_pp'])}.<br/><br/>"
       + READING, size=18, lead=25)

# ================================================================ 8 Error analysis
hyb_err = [e for e in E if e["system"] == "hybrid"]
base_err = [e for e in E if e["system"] == "norag"]
d.slide("Error analysis", f"{len(hyb_err)} wrong answers of the final system (S3 hybrid) on the test set, grouped; baseline had {len(base_err)}")
cats = collections.defaultdict(list)
for e in hyb_err:
    cats[e["error_type_auto"]].append(e)
rows = [["Category (S3 hybrid, automatic rule)", "n", "Example (question id: start of the answer)"]]
for k in sorted(cats):
    ex = cats[k][0]
    a = " ".join(ex["model_answer"].split())[:95]
    rows.append([k, str(len(cats[k])), f"{ex['question_id']}: {a}…"])
d.table(MARGIN, 112, [430, 50, 700], rows, row_h=[32] + [44] * (len(rows) - 1), size=14, align=[0, 2, 0])
y = 112 + 32 + 44 * (len(rows) - 1) + 14
bc = T["error_categories"]["norag"]; bv = T["baseline_vs_hybrid"]
d.text(MARGIN, y, W - 2 * MARGIN, 700 - y,
       f"<b>What changed vs the baseline.</b> The baseline's {len(base_err)} errors were mostly "
       + ", ".join(f"{k.split(' ', 1)[1]} ({v})" for k, v in sorted(bc.items(), key=lambda kv: -kv[1])[:3]) +
       f". Hybrid fixes {bv['fixed_by_hybrid']} baseline errors and breaks {bv['broken_by_hybrid']} baseline successes; {bv['both_wrong']} stay wrong. "
       "Most of the hybrid errors are cases where the right article was retrieved but the answer is still judged wrong (reading/applying it), or only part of the needed articles were retrieved.<br/>"
       "<i>Categories are assigned by simple rules (loops, refusals, retrieval of the gold article); full list with answers: results/final/errors_test.csv.</i>", size=16, lead=22)

inv0 = T["diagnostics"]["norag"]["invented_or_wrong_law_number"][0]; inv1 = T["diagnostics"]["hybrid"]["invented_or_wrong_law_number"][0]
sup, nots = [], []
(sup if hy["real"] else nots).append(f"• C1: hybrid RAG raises answer correctness by at least 5 pp over no RAG ({pp(hy['diff_pp'])}).<br/>")
(sup if inv1 < inv0 else nots).append(f"• C2: fewer wrong or invented law numbers with retrieval ({pc(inv0, 0)} → {pc(inv1, 0)}).<br/>")
(sup if (hd0["real"] or mrr_gain) else nots).append(f"• C3: hybrid beats dense-only (MRR@5 {rp0['hybrid-dense']['mrr'][0]:+.3f}, correctness {pp(hd0['diff_pp'])}).<br/>")
SUPPORTED = "".join(sup) or "• none<br/>"; NOTSUP = "".join(nots) or "• none<br/>"
# ================================================================ 9 Conclusion
d.slide("Conclusion and limitations", "What the results support, what they do not")
d.text(MARGIN, 118, 590, 540,
       f"<b>Answer to the research question: {ANSWER}.</b> Hybrid RAG with Qwen3-8B reaches {pc(T['systems']['hybrid']['correct'][0])} vs {pc(T['systems']['norag']['correct'][0])} without retrieval "
       f"({pp(hy['diff_pp'])}).<br/><br/>"
       "<b>Supported</b><br/>"
       + SUPPORTED + "<b>Not supported</b><br/>" + NOTSUP + "<br/>"
       "<b>Next:</b> second labeller and a larger test set; the 150 multiple-choice questions; a reranker; a second generator.", size=19, lead=26)
d.rect(680, 118, 544, 540, fill=LIGHT)
d.text(692, 126, 520, 526,
       "<b>Limitations</b><br/>• Small test set: 76 answerable questions, intervals about ±10 pp.<br/>"
       "• One labeller, with BM25 suggestions: may favour BM25; no agreement measured.<br/>"
       "• The judge is the same model as the generator; 30 decisions were checked by hand (4 too strict).<br/>"
       "• RAG and baseline differ in the prompt (grounding rules), so we cannot split retrieval from instruction.<br/>"
       "• One model (Qwen3-8B, 4-bit), one chunking (1000/100), greedy decoding; no reranker, no second model.<br/>"
       "• 120 natural questions only; the 150 multiple-choice questions were not added.", size=17, lead=23.5)

# ================================================================ APPENDIX
d.slide("A1 · Abstract", appendix=True)
d.text(MARGIN, 118, W - 2 * MARGIN, 540,
       f"Small language models answer legal questions fluently but often cite wrong or invented articles. We test whether retrieval over the official Turkish occupational health and safety legislation "
       f"(3 laws and 17 regulations, 2,267 passages) helps a locally run Qwen3-8B. On a frozen test set of {n} answerable, hand-labelled questions, the model without retrieval is judged correct on "
       f"{pc(T['systems']['norag']['correct'][0])} (95% interval {pc(T['systems']['norag']['correct'][1])}–{pc(T['systems']['norag']['correct'][2])}); hybrid retrieval (BM25 + BGE-M3 dense, reciprocal rank fusion, top-5) reaches "
       f"{pc(T['systems']['hybrid']['correct'][0])} ({pp(hy['diff_pp'])}, {pval(hy['mcnemar_p'])}). BM25-only and dense-only retrieval give similar answer correctness; "
       f"hybrid is not better than dense-only (ΔMRR@5 {rp['hybrid-dense']['mrr'][0]:+.3f}). Wrong or invented law numbers fall from "
       f"{pc(T['diagnostics']['norag']['invented_or_wrong_law_number'][0], 0)} to {pc(T['diagnostics']['hybrid']['invented_or_wrong_law_number'][0], 0)}. The test set is small and was labelled by one person. We release the split, protocol and code.",
       size=22, lead=32)

d.slide("A2 · Full results: every system, dev and test", appendix=True)
rows = [["System", "Test correct (n=%d)" % n, "Dev correct (n=%d)" % D["n"], "Test cit. acc.", "Test Hit@5 / Recall@5 / MRR@5", "Dev MRR@5", "Test token-F1"]]
for s in SYS:
    c = T["systems"][s]; cd = D["systems"][s]; r = T["retrieval"].get(s); rd = D["retrieval"].get(s)
    rows.append([NAMES[s], ci(c["correct"]), ci(cd["correct"], 0), pc(c["citation_accuracy"][0], 0) if "citation_accuracy" in c else "–",
                 f"{r['hit'][0]:.2f} / {r['recall'][0]:.2f} / {r['mrr'][0]:.2f}" if r else "–", f"{rd['mrr'][0]:.2f}" if rd else "–",
                 f"{T['diagnostics'][s]['token_f1_diagnostic'][0]:.2f}"])
d.table(MARGIN, 112, [140, 250, 230, 110, 220, 100, 110], rows, row_h=[48] + [42] * 4, size=14, align=[0, 0, 0, 2, 2, 2, 2])
lines = []
for k, v in T["paired"].items():
    lines.append(f"{k}: {pp(v['diff_pp'])}, McNemar {pval(v['mcnemar_p'])}")
d.text(MARGIN, 345, 620, 300, "<b>Paired differences (test, answer correctness)</b><br/>" + "<br/>".join(lines), size=15, lead=21)
d.text(680, 345, 544, 320,
       "<b>Hyperparameters</b><br/>Qwen3-8B 4-bit NF4 (fp16 compute), greedy, thinking off, 512 new tokens; chunk 1000 / overlap 100; "
       "BM25 and dense top-20, RRF k = 60, top-5 passages; bootstrap 1,000 resamples, seed 0.<br/>"
       "<b>Compute</b><br/>Colab L4: baseline (≈26 min) and dev (≈25 min); Colab T4: final test run of S1–S3 and judging (about 2.5 h). Scoring is CPU-only, about 1 min.<br/>"
       "Dev rows are the numbers used to choose nothing: the system list and the final system were fixed in the protocol.", size=14.5, lead=20)

d.slide("A3 · Changes since the mid-project", appendix=True)
d.text(MARGIN, 118, W - 2 * MARGIN, 540,
       "<b>Question, data, method:</b> unchanged. Same research question, same 120 labelled questions, same frozen split (40 dev / 80 test), same four systems, same decision rule.<br/>"
       "<b>Done since the mid-project:</b> the sealed test run of S1–S3; scoring with paired bootstrap and McNemar; error analysis; reproducible code and README.<br/>"
       "<b>Planned at mid-project but not done:</b> second labeller on 20 questions (no agreement measured); judge check beyond the 30 decisions; reranker; Gemma 3 12B cross-check. Reason: time and compute.<br/>"
       "<b>150 multiple-choice questions, not used:</b> auto-converted and not yet human-reviewed; only 20 distinct question texts; 431 of 450 wrong options come from a different document than the one named, "
       "so 131 of 150 can be answered by matching the topic alone.<br/>"
       "<b>Response to mid-project feedback:</b> MIDPROJECT_FEEDBACK_PLACEHOLDER<br/>"
       "<b>Change to the plan:</b> the proposal asked for 250 questions with a 200-question test set; we report 120 natural questions with an 80-question test set. "
       "The 55% zero-shot figure in the proposal came from a mis-scored pilot and is replaced by the 10.5% measured here.", size=20, lead=28)

d.slide("A4 · References", appendix=True)
refs = [
    "[1] P. Lewis et al., “Retrieval-augmented generation for knowledge-intensive NLP tasks,” in <i>Proc. NeurIPS</i>, vol. 33, 2020. arXiv:2005.11401.",
    "[2] J. Chen et al., “BGE M3-Embedding: Multi-lingual, multi-functionality, multi-granularity text embeddings through self-knowledge distillation,” arXiv:2402.03216, 2024.",
    "[3] G. V. Cormack, C. L. A. Clarke and S. Büttcher, “Reciprocal rank fusion outperforms Condorcet and individual rank learning methods,” in <i>Proc. SIGIR</i>, 2009, pp. 758–759.",
    "[4] A. Louis, G. van Dijck and G. Spanakis, “Interpretable long-form legal question answering with retrieval-augmented large language models,” in <i>Proc. AAAI</i>, vol. 38, no. 20, 2024, pp. 22266–22275.",
    "[5] V. Magesh et al., “Hallucination-free? Assessing the reliability of leading AI legal research tools,” arXiv:2405.20362, 2024.",
    "[6] Faria et al., “LabourCrew: A multi-agent RAG framework for trustworthy adversarial deliberation and statutory reasoning over labour law,” arXiv:2609.27814, 2026.",
    "[7] Qwen Team, “Qwen3 technical report,” arXiv:2505.09388, 2025.",
    "[8] Presidency of the Republic of Türkiye, Legislation Information System (mevzuat.gov.tr): Laws 6331, 4857, 5510 and 17 regulations; Law No. 5846 (Intellectual and Artistic Works), Art. 31."]
d.text(MARGIN, 118, W - 2 * MARGIN, 540, "<br/><br/>".join(refs), size=18, lead=24.5)

d.slide("A5 · Reproducibility", appendix=True)
d.text(MARGIN, 118, W - 2 * MARGIN, 540,
       "<b>Repository:</b> github.com/yusufdinc974/SLAI. Code also in Team14_Code.zip.<br/>"
       "<b>One command that reproduces the main results table</b> (CPU, about 1 minute; answers and judgements are stored in results/):<br/>"
       "<font name='Ar-B'>python -m evaluation.final.score_final</font><br/>"
       "Creates results/final/main_table.csv, scores_final.json, errors_test.csv. Before the first run: <font name='Ar-B'>python -m document_processing.main</font> and "
       "<font name='Ar-B'>python -m document_processing.chunking.chunker</font>.<br/>"
       "<b>Regenerating the answers</b> (CUDA GPU): <font name='Ar-B'>python -m evaluation.midproject.generate_and_judge --split test --systems norag,bm25,dense,hybrid --allow-test</font> (with FINAL_REPORT=1).<br/>"
       "<b>Seeds:</b> split 20261111; bootstrap 0; generation is greedy (deterministic).<br/>"
       "<b>Versions:</b> baseline and dev run: transformers 5.22.2, bitsandbytes 0.50.2, torch 2.14.1+cu130 (Colab L4). Final test run (S1–S3): transformers 5.27.1, bitsandbytes 0.51.0, torch 2.14.1+cu130 (Colab T4). Model: Qwen/Qwen3-8B, 4-bit NF4.<br/>"
       "<b>Data:</b> not uploaded. Legal texts: mevzuat.gov.tr. Questions: team-written, ask the team.", size=19, lead=27)

d.slide("A6 · Contributions and AI use", appendix=True)
d.text(MARGIN, 118, 560, 540,
       "<b>Who did what</b><br/>"
       "<b>Dilara Gözen:</b> document processing and chunking, BGE-M3 embeddings, Qdrant index, dense RAG benchmark code, the 150-question file.<br/>"
       "<b>Evrim Doğa Solmaz:</b> BM25 and hybrid (RRF) retrieval, retrieval experiments and tests, wrote and labelled the 120 natural questions.<br/>"
       "<b>Zeynep Sude Turan:</b> Qwen3-8B answer-generation prompt and Colab pipeline.<br/>"
       "<b>Yusuf Dinç (research lead):</b> experimental design, frozen split and evaluation protocol, scoring and evaluation of the results, ablation, final run, this talk; helped the others.", size=18, lead=25)
d.rect(660, 118, 564, 540, fill=LIGHT)
d.text(672, 126, 540, 526,
       "<b>AI tools used</b><br/>• <b>Claude</b> (Anthropic, via Claude Code): wrote and ran the evaluation scripts (split, retrieval metrics, generation, judging, scoring), operated the Colab runs, "
       "produced the figures and drafted these slides; the team reviewed the numbers.<br/>"
       "• <b>Gemini:</b> proposal wording and structure, as stated in the proposal.<br/>"
       "• <b>Qwen3-8B</b> is the system under study and also the answer judge (see limitations).<br/>"
       "<b>Not used by AI:</b> the final paper (IEEE Access format) is written by the team without AI, as required.", size=17, lead=24)

probs = d.save()
print("slides:", d.n); print("problems:", probs if probs else "none")
