# SLAI · Team 14 | Turkish occupational health and safety law

## Canlı sohbeti Colab’da çalıştırın

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/yusufdinc974/SLAI/blob/main/SLAI_Live.ipynb)

1. [SLAI Live defterini açın](https://colab.research.google.com/github/yusufdinc974/SLAI/blob/main/SLAI_Live.ipynb) ve Google hesabınızla giriş yapın.
2. **Çalışma zamanı → Çalışma zamanı türünü değiştir** menüsünde **T4 GPU** seçili olsun.
3. **Tümünü çalıştır** düğmesine bir kez basın. Colab GitHub uyarısı gösterirse kodu inceleyip devam edin.
4. Son hücredeki **SLAI · Canlı sohbeti aç** bağlantısına tıklayın. Sayfada **Qwen3-8B · Canlı arama** göründüğünde sorunuzu yazın.

### Sohbet ekranı

<img src="slai-avatar.png" alt="SLAI piksel avatarı" width="64" height="64">

Botun yeni yanıtlarında ve sohbet geçmişinde aynı [piksel avatarı](slai-avatar.png) görünür. Önce **Mevzuat pasajları aranıyor**, ardından **Kaynaklar bulundu. Yanıt hazırlanıyor** mesajını görürsünüz. Qwen metni ürettikçe yanıt parça parça ekrana gelir. Yanıt tamamlandığında kaynakları açıp ilgili pasajları okuyabilirsiniz.

Akış, ilk sözcükleri daha erken görmenizi sağlar. Toplam üretim süresi soruya, yanıt uzunluğuna ve GPU’ya göre değişir. İlk açılışta BGE-M3 modelinin yüklenmesi ek süre alabilir.

### Oturum ve güncellemeler

Eski bir Colab oturumunda defterin hücrelerini yeniden çalıştırmak mevcut proje kopyasını kullanır. En güncel kodu ve avatarı almak için yukarıdaki defteri yeni bir çalışma zamanında açın. Önce saklamak istediğiniz yanıtları kopyalayın. Sohbet geçmişi oturumlar arasında taşınmaz.

Her kullanıcı kendi Colab oturumunu açar. GitHub anahtarı, Drive bağlama veya yerel kurulum gerekmez. İlk çalıştırma model ve veri indirmeleri nedeniyle birkaç dakika sürebilir. GPU kotası ve proje arşivlerine erişim gerekir. Sohbet bağlantısı geçicidir. Ekip arkadaşlarınızla yukarıdaki **defter bağlantısını** paylaşın.

Varsayılan Hybrid yöntemi BM25 ve BGE-M3 sonuçlarını birleştirir. Qwen3-8B, 2.267 pasaj arasından seçilen beş pasajla yanıt üretir. Sol menüdeki **Ayarlar** bölümünden arama yöntemi, kaynak sayısı ve kaynak görünümünü değiştirebilirsiniz. Bu defter toplu deneyleri çalıştırmaz ve canlı arama başarısız olursa demo moduna geçmez.

**Sorun giderme**
GPU yoksa T4 seçimini ve kotanızı kontrol edin. Drive indirme hatasında arşiv erişimini kontrol edip tekrar deneyin. Oturum kesildiyse yeniden bağlanın. Çalışma zamanı silindiyse tüm hücreleri yeniden çalıştırın. İşiniz bitince GPU kullanımını durdurmak için çalışma zamanının bağlantısını kesin ve silin.

**Yerel demo**
Depo kökünde `python -m pip install streamlit` ve ardından `python -m streamlit run app.py` çalıştırın. Yerel demo kayıtlı pasajlarda arama yapar. Canlı Qwen için yukarıdaki Colab defterini kullanın.

Hybrid retrieval raised Qwen3-8B answer accuracy from **8/76 (10.5%) to 43/76 (56.6%)** on the frozen, answerable test questions. The paired gain was 46.1 percentage points (95% bootstrap interval +32.9 to +59.2, exact McNemar p < 0.001). Hybrid did not clearly outperform dense retrieval (p = 0.064).

## Reproduce the presentation table

From the repository root in an extracted GitHub ZIP or a clone, run this command with Python 3.10 or later.

```sh
python evaluation/presentation_table.py
```

The command reads saved predictions and rankings using the Python standard library. No GPU, model downloads, Git history or external packages are required. If using Windows, `py evaluation/presentation_table.py` also works with the Python launcher.

| System | Dev accuracy (39) | Test accuracy (76) | Test 95% interval | Test MRR@5 |
|---|---:|---:|---:|---:|
| No retrieval | 12.8% | 10.5% | 3.9–17.1% | — |
| BM25 | 48.7% | 50.0% | 38.2–60.5% | 0.746 |
| Dense | 33.3% | 44.7% | 34.2–56.6% | 0.766 |
| Hybrid | 46.2% | 56.6% | 46.1–68.4% | 0.746 |
| Hybrid + reranker | 51.3% | 53.9% | 42.1–65.8% | 0.826 |

## Data and evaluation

- Three laws and 17 regulations from mevzuat.gov.tr yielded 2,267 passages with article metadata. Target length was 1,000 characters with 100 characters of overlap.
- [120 open questions](data/answers/answers_120.json) and [frozen split](data/eval/split_midproject.json) with no training, 40 development and 80 test questions. Five were unanswerable, leaving 39 and 76 respectively. The earlier 55% pilot used only 20 questions. It is not the frozen-test baseline.
- The baseline answers from memory. The RAG prompt asks Qwen to use the five supplied passages and cite their IDs. Hybrid combines BM25 and BGE-M3 using reciprocal rank fusion. The reranker changes only the order of those five passages.
- Qwen3-8B generated and graded open answers with greedy decoding. We used a binary reference-based judge and citation accuracy. No RAGAS, Citation F1, Gemma cross-check or independent double labelling was completed. Split seed 20261111. Paired bootstrap seed 0, 1,000 samples. See the [protocol](docs/eval_protocol_midproject.md).
- [150 additional multiple-choice items](results/mcq/README.md) share 20 question stems and were reused across exploratory experiments. They are separate from the frozen open test.

## Evidence and code

[Original answers](results/midproject) · [Development reranking](results/hybrid39) · [Frozen predictions and scores](results/frozen76) · [Error analysis](results/frozen76/errors.csv) · [Multiple-choice statistics](results/mcq/stats)

The mid-project files needed by the table come from commit 361f466. For the final test, 299 distinct prompts produced 304 system records on a Tesla T4. Five cases reused identical inputs. Reordering passages raised test MRR by 0.0792, below the 0.08 threshold, and cost two correct answers.

[Document processing](docs/dilara-calisma.md) · [Hybrid retrieval](docs/evrim-calisma.md) · [Historical project plan](docs/proposal_readme_2026-11-06.md)

## Alternatif olarak defter içinde tam ekran sohbet

[SLAI.ipynb](SLAI.ipynb) içinde GPU seçin. Kurulum, model, ayarlar, sistem mesajı, fonksiyonlar, Drive veri indirme ve Retrieval hücrelerini sırayla çalıştırın. Ardından **Colab Chatbot Arayuzu** hücresindeki **Tam ekran** düğmesini kullanın. Bu sürümde canlı indeks bulunamazsa kayıtlı pasajlarla demo arama açılır. GTÜ temalı Streamlit sürümü için sayfanın başındaki Colab bağlantısını kullanın.
