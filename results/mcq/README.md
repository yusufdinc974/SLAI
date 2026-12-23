# 150 soruluk çoktan seçmeli İSG deneyi

[İstatistiksel değerlendirme ve güven aralıkları](stats/README.md) · [Eşleştirilmiş karşılaştırmalar](stats/paired.csv)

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

comparison.csv içinde rerank_vs_hybrid sütununda +1 kazanım, -1 kayıp, 0 değişmeyen doğruluk anlamına gelir. Yedi yöntem de aynı 39 soruyu kaçırdı. Hybrid + Reranker 64 kez A, 17 kez B seçti. Anahtarda 35 A ve 39 B var. V3 bu olası konum etkisini inceliyor.


## V3 · Teslim özeti

150 çoktan seçmeli İSG sorusunda en yüksek doğruluk %56 (84/150) oldu. Hybrid arama ve yeniden sıralamayla seçilen üç pasaj sabit tutuldu. Qwen3-8B her soruyu dört farklı şık sırasıyla yanıtladı. Puanlar özgün seçeneklere geri eşlenip ortalandı. Tek sıralı yönteme göre 10 hata düzeldi, 9 doğru kaybedildi. Dört kat model çağrısıyla elde edilen net bir soruluk fark sınırlıdır. Bu nedenle uygulama için tek sıralı H3 önerilir.

| Koşul | Doğru / 150 | Doğruluk |
|---|---:|---:|
| H3 · Hybrid + Reranker, 3 pasaj | 83 | %55,33 |
| H5 · 5 pasaj | 79 | %52,67 |
| H10 · 10 pasaj | 69 | %46,00 |
| O3 · Şık başına ayrı arama, 3 pasaj | 81 | %54,00 |
| H3_avg · H3, dört sıranın ortalaması | 84 | %56,00 |
| O3_avg · O3, dört sıranın ortalaması | 71 | %47,33 |

H3 tahminlerinin 150'si de V2 Hybrid + Reranker ile aynıydı. V2 kaynaksız model 76 doğru yanıt verdi. H3 bu sonucu 7 soruyla geçti. Pasaj sayısını 3'ten 10'a çıkarmak 14 doğru kaybettirdi. Şık sırası değiştiğinde H3 için 82, O3 için 68 soruda en az bir kez farklı seçenek seçildi. Sıraya duyarlılık, ortalamanın her yöntemde başarıyı artıracağını göstermiyor.

**Sınırlılıklar.** Aynı sorular deney tasarımında tekrar kullanıldı ve yalnızca 20 farklı soru kökü vardı. Bu sonuçlar keşif amaçlıdır. Ara rapordaki 39 açık uçlu geliştirme sorusu farklı bir değerlendirmedir. Buradaki oranlardan açık uçlu test başarısı veya genellenebilir bir artış çıkarılamaz.

[Özet tablo](v3/summary.csv) · [1.500 model çıktısı ve 300 ortalama kararı](v3/answers.jsonl)
