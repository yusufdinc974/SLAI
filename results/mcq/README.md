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

## V2 · Deney hazır, sonuç bekleniyor

[Colab defteri](../../SLAI_MCQ_150_v2.ipynb) yedi koşulda ilk token için A/B/C/D puanlarını karşılaştırır. Yeniden sıralamanın ve istemin etkisini V2 içinde ölçün. V1 serbest metin üretimi kullanır.
