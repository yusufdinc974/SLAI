# Açık uçlu geliştirme seti · Hybrid ve yeniden sıralama

Ara projedeki cevaplanabilir 39 geliştirme sorusunda BGE-Reranker-v2-M3, Hybrid'in getirdiği aynı beş pasajın sırasını değiştirdi. Doğru mevzuat maddesini ilk sırada bulan soru sayısı 25'ten 35'e çıktı. MRR@5 artışı +0,150 oldu. Farkın %95 eşleştirilmiş bootstrap güven aralığı +0,045 ile +0,259 arasındaydı. Bu sonuç ara projede belirlenen +0,08 ve sıfırı dışlayan güven aralığı ölçütlerini geliştirme setinde karşıladı.

| Ölçüt | Hybrid | Hybrid + yeniden sıralama | Fark |
|---|---:|---:|---:|
| Doğru cevap | 18/39 (%46,15) | 20/39 (%51,28) | +5,13 yüzde puan |
| İlk sırada doğru madde | 25/39 | 35/39 | +10 soru |
| MRR@5 | 0,773 | 0,923 | +0,150 |
| Hit@5 | %97,44 | %97,44 | 0 |
| Recall@5 | %82,48 | %82,48 | 0 |

Qwen3-8B hakemine göre q17, q42, q54, q97 ve q120 düzeldi. q28, q33 ve q80 yanlış puanlandı. Net iki ek doğru cevabın karşılığı olan +5,13 puanlık farkın %95 güven aralığı −10,26 ile +17,95 puan arasındaydı (iki yönlü kesin McNemar p=0,727). Doğruluk için öngörülen 5 puan eşiği gözlenen farkta aşıldı ancak istatistiksel üstünlük gösterilemedi.

## Yöntem ve kapsam

- [Ara proje kayıtları](https://github.com/yusufdinc974/SLAI/tree/361f466/results/midproject) ile soru kimlikleri, önceki kararlar, pasaj kimlikleri ve ilk doğru maddenin eski sırası eşleştirildi. Sıralama her soruda değişti. Eski cevapların hiçbiri yeniden kullanılmadı.
- [Colab ek hücresi](../../hybrid39.py) eski RAG ve hakem istemlerini kullanır. Qwen3-8B hem cevap üretir hem referansla karşılaştırır. Puanlar insan değerlendirmesi değildir. Bootstrap 1.000 tekrar ve başlangıç değeri 0 ile soru çiftlerini örnekler.
- Hit@5 ve Recall@5 aynı beş pasaj kullanıldığı için sabittir. Bu deney ilk 20 adaydan seçim yapmayı ölçmez. Bağımsız test seti ve 150 çoktan seçmeli soru bu analize dahil edilmedi.

[Özet ve güven aralıkları](summary.json) · [Soru bazında karşılaştırma](comparison.csv) · [Yanıtlar ve hakem kararları](answers.jsonl)
