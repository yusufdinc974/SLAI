# Çoktan seçmeli İSG sorularında istatistiksel değerlendirme

## Kaynaksız Qwen3-8B için üç ayrı başlangıç skoru

| Veri | Puanlama | Doğru / puanlanan | Doğruluk |
|---|---|---:|---:|
| [Ara proje, açık uçlu geliştirme](https://github.com/yusufdinc974/SLAI/blob/c2335ef/results/midproject/answers_dev.jsonl) | Model hakem | 5/39 | %12,82 (sunumda %13) |
| [Ara proje, açık uçlu test](https://github.com/yusufdinc974/SLAI/blob/c2335ef/results/midproject/answers_test.jsonl) | Model hakem | 8/76 | %10,53 |
| [V2, dört seçenekli sorular](../v2/answers.jsonl) | En yüksek puanlı harfin anahtarla eşleşmesi | 76/150 | %50,67 |

Ara projede puanlanmayan 1 geliştirme ve 4 test sorusu payda dışındadır. Çoktan seçmeli deneyde model seçenekleri görür ve birini seçer. Soru seti, görev ve puanlama birlikte değiştiği için bu üç oran modelin zaman içindeki gelişimini ölçmez. V3 karşılaştırmasında yalnızca aynı 150 sorunun V2 kaynaksız tahminleri kullanıldı.

## Raporda kullanılabilecek sonuç

150 soruda en yüksek gözlenen doğruluk, Hybrid arama ve yeniden sıralamayla seçilen üç pasaj üzerinde şık sırasını dört kez döndürüp puanları ortalayınca elde edildi (84/150, %56,00). Kaynaksız Qwen3-8B 76 soruyu doğru yanıtladı (%50,67). İki yöntemin yanıtları karşılaştırıldığında 27 yanlış düzeldi ve 19 doğru kaybedildi. Net fark +5,33 yüzde puandı (%95 eşleştirilmiş bootstrap güven aralığı −3,33 ile +14,00 puan, iki yönlü kesin McNemar p=0,302). Gözlenen fark 5 puan eşiğini geçti. Güven aralığı sıfırı içerdiği için proje protokolündeki üstünlük ölçütü karşılanmadı.

## Bileşenlerin etkisi

Farklar ilk yöntemden karşılaştırma yöntemi çıkarılarak hesaplandı. Aralıklar yüzde puan cinsinden ve tekil karşılaştırma düzeyindedir. Tablodaki p değerleri düzeltme öncesidir.

| Karşılaştırma | Net doğru | Fark | %95 güven aralığı | p |
|---|---:|---:|---:|---:|
| H3 ve kaynaksız model | +7 | +4,67 | −3,35 ile +12,67 | 0,360 |
| Hybrid ve Dense | +2 | +1,33 | −5,33 ile +8,67 | 0,845 |
| Hybrid'e yeniden sıralama ekleme | +4 | +2,67 | −4,67 ile +10,67 | 0,608 |
| H3'e şık rotasyonu ekleme | +1 | +0,67 | −4,67 ile +6,67 | 1,000 |
| Üç yerine beş pasaj | −4 | −2,67 | −8,67 ile +3,33 | 0,557 |
| Üç yerine on pasaj | −14 | −9,33 | −16,00 ile −2,67 | 0,013 |

H3, Hybrid + Reranker ile üç pasajı özgün şık sırasıyla kullandı. H3 tahminleri V2 Hybrid + Reranker ile 150 sorunun tamamında aynıydı. H3'te 82 soruda şık sırası değişince seçilen içerik en az bir kez değişti. Dört sıranın ortalaması 10 yanlışı düzeltti ve 9 doğruyu kaybetti. Tek sıralı H3, hesaplama maliyeti açısından makul bir seçimdir.

On pasajla gözlenen düşüş dikkat çekiyor. İncelenen 20 karşılaştırma tek aile sayılıp Holm düzeltmesi uygulanınca bu farkın p değeri 0,251 oldu. Düzeltilmiş p değeri 0,05 altında kalan karşılaştırma yok. Bu bulgu yöntemlerin eşdeğer olduğunu kanıtlamaz.

## Güvenilirlik ve kapsam

- Aynı sorunun farklı koşullardaki sonuçları soru kimliğiyle eşleştirildi. Birden fazla rotasyon bağımsız gözlem sayılmadı. Şık harfleri özgün sıralarına dönüştürülmüş olarak okundu.
- NumPy ile 0 başlangıç değeri ve 1.000 tekrarlı yüzdelik bootstrap kullanıldı. Her tekrarda 150 soru yerine koyarak seçildi ve tüm yöntemler aynı örneklemde karşılaştırıldı. Kesin McNemar testi yalnızca iki yöntemin doğruluk açısından ayrıştığı soruları kullanır.
- 20 benzersiz soru kökü bulunduğu için ikinci analizde kökler bütün hâlinde yeniden örneklendi. Her tekrarda 20 kök yerine koyarak seçildi ve toplam doğruluk soru sayısına göre ağırlıklandırıldı. En yüksek skor ile kaynaksız model arasındaki farkın bu aralığı da sıfırı içerdi (−2,06 ile +13,34 puan). Az sayıda kök ve sorular arasındaki olası bağımlılık kesinliği sınırlar.
- İnceleme işaretli beş soru çıkarılınca aynı fark +5,52 puan oldu (84/145 ve 76/145). Ana sonuçlar tüm 150 soruyu içerir.
- V1 serbest metin, V2 ve V3 şık puanları kullanır. V1 için katı ve ilk satır puanlamaları ayrı değerlendirildi. V1 ile V2 arasında doğrudan etki hesabı yapılmadı. V3'teki en iyi yöntem sonuçlar görüldükten sonra seçildi. Aynı sorular geliştirmede tekrar kullanıldığı için analiz keşif amaçlıdır. Holm düzeltmesi veri tekrar kullanımını gidermez.
- Bu sonuçlar bağımsız final testi, açık uçlu cevap doğruluğu, kaynak sadakati veya MRR artışı hakkında kanıt sunmaz. Kaynaksız model karşılaştırması Naive RAG karşılaştırmasından ayrıdır.

## Yeniden üretim

Depo kökünde Python ve NumPy ile `python evaluation/mcq_stats.py` çalıştırılır. Yalnızca arşivdeki cevaplar ve soru anahtarı okunur. Hesaplamada NumPy 2.4.3 kullanıldı.

- [Doğruluklar](accuracy.csv) her koşul için yüzde ve güven aralıklarını içerir. V1'de `_first` ilk satırı, V3'te `_r1` ile `_r3` kaydırılmış sıraları, `_avg` puan ortalamasını gösterir.
- [Eşleştirilmiş sonuçlar](paired.csv) kazanım, kayıp, fark, iki güven aralığı, ham ve Holm düzeltmeli p değerlerini verir. `stem_` kök bazında yeniden örneklemeyi, `unflagged_` beş işaretli soru hariç sonuçları gösterir.
- [Şık sırası denetimi](rotation.csv) H3 ve şık bazlı arama O3 için dört sırada seçilen özgün harfleri ve kararın değişip değişmediğini gösterir.
