# 150 soruluk çoktan seçmeli İSG deneyi

## V1 · Colab sonuçları

Qwen3-8B 4-bit, size_1000_overlap_100, 2.267 pasaj, soru ve şıklarla arama, ilk 3 pasaj. Her yöntem aynı 150 soruyu yanıtladı.

| Yöntem | Tek şık biçiminde doğru | Biçime uymayan | İlk satırdaki şık doğru |
|---|---:|---:|---:|
| BM25 | 66 (%44,00) | 17 | 71 (%47,33) |
| Dense | 82 (%54,67) | 5 | 84 (%56,00) |
| Hybrid RRF | 75 (%50,00) | 7 | 78 (%52,00) |

[v1/answers.jsonl](v1/answers.jsonl) orijinal Colab çıktısıdır. [Denetim tablosu](../../mcq_audit_150.csv) ilk satırında tek şık bulunan açıklamalı cevapları da puanlar. Bu ek analizde 29 biçim ihlalinden 10 tanesi doğru sayıldı. Her iki hesapta da payda 150.

[Veri setinde](../../benchmark/benchmark_150_multiple_choice.json) 20 farklı soru kökü var. İnsan incelemesi için işaretli 5 soru hesaplamaya dahil. Sonuçlar açık uçlu ara proje puanlarıyla doğrudan karşılaştırılamaz.

## V2 · Colab sonuçları

[Colab defteri](../../SLAI_MCQ_150_v2.ipynb) yedi koşulda ilk token için A/B/C/D puanlarını karşılaştırır. Yeniden sıralamanın ve istemin etkisini V2 içinde ölçün. V1 serbest metin üretimi kullanır.

[Ham tahminler](v2/answers.jsonl) · [Özet](v2/summary.csv) · [Soru bazında karşılaştırma](v2/comparison.csv)

| Yöntem | Doğru / 150 | Doğruluk |
|---|---:|---:|
| No RAG | 76 | %50,67 |
| BM25 | 69 | %46,00 |
| Dense | 77 | %51,33 |
| Hybrid | 79 | %52,67 |
| Dense + Reranker | 78 | %52,00 |
| Hybrid + Reranker | 83 | %55,33 |
| Hybrid + alternatif istem | 72 | %48,00 |

Hybrid + Reranker, Hybrid'e göre 19 yanlışı düzeltti ve 15 doğruyu kaybetti (net +4). No RAG karşısında 25 kazanım, 18 kayıp var (net +7). İki yönlü kesin McNemar testinde sırasıyla p=0,608 ve p=0,360. Tekrarlanan soru kökleri bağımsızlık varsayımını zayıflatıyor. Bu keşif deneyi kalıcı üstünlük göstermiyor.

comparison.csv içinde rerank_vs_hybrid sütununda +1 kazanım, -1 kayıp, 0 değişmeyen doğruluk anlamına gelir. Yedi yöntem de aynı 39 soruyu kaçırdı. Hybrid + Reranker 64 kez A, 17 kez B seçti. Anahtarda 35 A ve 39 B var. Şık sırasının etkisi için dengeli rotasyon deneyi önerilir.
