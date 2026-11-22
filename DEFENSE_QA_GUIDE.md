# Savunma Soruları ve Sözlü Sınav Rehberi (Defense Q&A Guide)

Bu rehber, hem **video sunumundaki 10 savunma sorusu** (Bölüm A'nın tamamı + B–G'den seçeceğin 1'er soru) hem de **15. hafta sözlü sınavındaki tüm sorular** için kendi projendeki gerçek deney sonuçlarına dayalı konuşma notlarıdır. *(Videoda kağıttan okumadan kendi cümlelerinle anlatman gerekir; aşağıdaki maddeleri hatırlatıcı olarak kullan.)*

---

## Bölüm A: Kodun ve Sonuçların (4 Soru — Video İçin Hepsi Zorunlu)

### A1. JSON temizleme / değerlendirme kodundan bir satır seç, ne yaptığını anlat ve kaldırınca ne olduğunu göster
- **Seçilecek satır** (`src/utils.py` içinde `turkish_lower`):
  ```python
  return text.replace("İ", "i").replace("I", "ı").lower()
  ```
- **Ne yapıyor?** Türkçedeki büyük noktalı `İ` harfini `i`, büyük noktasız `I` harfini `ı` yapıp metni küçültür.
- **Kaldırılınca ne olur?** `defense_experiments.json` içindeki `A1_line_removal` karşılaştırmasında standart `.lower()` ile `İSTANBUL` ve `istanbul` eşleşmez (`False`); Türkçe dönüşüm satırıyla eşleşir (`True`). Bu fark entity değerlendirmesinde doğru bir varlığın yanlış sayılmasına yol açabilir.

### A2. AI asistanının önerdiği ama kullanmadığın bir şey oldu mu? Neden?
- **Örnek 1 (Ollama `format="json"` + `json_schema` yerine doğrudan `format=RESPONSE_SCHEMA`)**: Eski örneklerde `format="json"` geçilip şema sadece promptta bırakılıyordu; bunun yerine Ollama 0.40.12'nin desteklediği doğrudan `format=RESPONSE_SCHEMA` (JSON Schema sözlüğü) kullanıldı ki `enum` ve `required` alanları token seviyesinde zorunlu kılınsın.
- **Örnek 2 (Veri seti seçimi — `savasy/ttc4900` yerine `batubayk/TR-News`)**: `ttc4900` tüm harfleri küçük harfe çevrilmiş ve alt çizgili (`koray_aydın`, `ak_parti`) olduğu için gerçekçi Türkçe NER ve `İ/I` büyük-küçük harf testlerini bozuyordu; bu yüzden gerçek büyük/küçük harfli `batubayk/TR-News` seçildi.

### A3. Sonuçlarından seni en çok şaşırtan ne oldu? Nasıl açıklarsın?
- **Şaşırtan bulgu 1**: Promptta *"Kesinlikle markdown kod bloğu yazma"* dememize rağmen `prompt-only` Türkçe sistem promptunda `qwen2.5:7b` **120/120 (%100)** örnekte ```` ```json ```` ekledi (`raw_json_rate = %0.0`). Buna karşın aynı talimatı **İngilizce** verdiğimizde (`0-shot EN prompt`, Bölüm F) `raw_json_rate` **%100.0** oldu — çünkü modelin format talimatına uyumu eğitim verisindeki İngilizce yoğunluğuna göre daha güçlü.
- **Şaşırtan bulgu 2**: `CoT-before-JSON` (önce düşün, sonra JSON üret) stratejisi 20 örnekte sınıflandırma doğruluğunu **%90.0'dan %100.0'a** ve entity partial F1'i **%71.4'ten %78.6'ya** çıkardı; buna karşılık yanıt süresi yaklaşık üç kat arttı (`1.03s -> 2.92s`). Prompt-only ham yanıt JSON olmadığı için yine temizleme gerekir.

### A4. `format` parametreli ve parametresiz sonuçların farkını açıkla
- **Format geçerliliği**: `prompt-only` modda Ham JSON parse başarısı **%0.0** (T=0.0 ve T=1.0), temizleme (`clean_output`) sonrası **%100.0** oldu. `schema-constrained` (`format=RESPONSE_SCHEMA`) modda ise ham JSON başarısı doğrudan **%100.0** oldu ve `schema_valid_rate = %100.0` sağlandı.
- **Görev doğruluğuna etkisi**:
  - `T=0.0`: Sınıflandırma doğruluğu `prompt-only` **%86.7** vs `schema-constrained` **%85.8**; Entity Exact F1 **%71.5** vs **%71.7** (Partial F1 **%79.3** vs **%78.8**).
  - `T=1.0`: Sınıflandırma doğruluğu **%86.7** vs **%85.8**; Entity Exact/Partial F1 **%71.6 / %79.0**'dan **%72.9 / %80.3**'e yükseldi.
  - **Neden?** Şema kısıtlaması geçersiz tokenları maskeleyerek sonraki otoregresif adımlardaki olasılık dağılımını ve KV-cache bağlamını değiştirir. Ayrıca gereksiz markdown tokenları üretilmediği için `schema-constrained` T=0.0'da daha hızlıdır (`0.98s` vs `2.34s`).

---

## Bölüm B: Dil Modelleri ve Attention

- **B1 (n-gram vs Transformer)**: n-gram sabit bir $(n-1)$ bağlam penceresinde sayım/koşullu olasılık kullanır, uzun mesafe bağımlılıkları göremez ve veri seyrekleşmesi (sparsity) yaşar. Transformer ise tüm geçmiş tokenları **self-attention** ($Q, K, V$) ile birbirine bağlayarak bağlamsal temsiller üretir ve son katmandaki logits üzerinden `softmax` ile sonraki token olasılıklarını hesaplar.
- **B2 (Few-shot & prompt uzunluğu vs süre — DENEYLİ)**: Attention prefill maliyeti prompt uzunluğu $L$ ile büyür ($O(L^2)$ dikkat matrisi / bellek bant genişliği). Deneyimizde (`B2_prompt_length_latency`):
  - 0-shot (`363.1` token) → `0.94s`
  - 3-shot (`780.1` token) → `0.80s` *(çıktı uzunluğu `40.25 -> 33.38` tokena düştüğü için decode süresi kısaldı)*
  - 6-shot (`1211.1` token) → `1.70s` *(prefill maliyeti belirgin biçimde arttı)*.

---

## Bölüm C: Üretim (Generation) Parametreleri

- **C1 (Temperature artışı)**: `T=0.0 -> T=1.0` artışında `prompt-only` T=1.0 şans eseri hâlâ temizlenebildi (`clean_json_rate = 100%`), ancak daha düşük olasılıklı tokenlar seçilebildiği için dağılım çeşitlenir. Yüksek sıcaklıkta `schema-constrained` (`T=1.0`) yapısal hatayı sıfırda tutarken Entity F1'i **%80.3**'e taşıdı.
- **C2 (`temperature=0` determinizm — DENEYLİ)**: Deneyimizde 5 örnekte `T=0` ile iki tekrar **%100** aynı sonucu verdi. Ancak büyük modellerde veya farklı GPU/batching ortamlarında kayan nokta toplama sırası (floating-point non-associativity) ve paralel çekirdek zamanlaması nedeniyle nadiren küçük farklar oluşabilir; `seed` sabitlemek tekrarlanabilirliği artırır.
- **C3 (`Top-K=1` vs `temperature=0` ve `Top-K + Top-P`)**: `Top-K=1` yalnızca en yüksek olasılıklı tek tokenı seçtiği için (greedy decoding) `temperature` değerinden bağımsız olarak `T=0` ile **%100 aynı** sonucu verir (deneyde doğrulandı). `Top-K` ve `Top-P` birlikte kullanıldığında önce en olası `K` aday tutulur, ardından kümülatif olasılığı `P`'ye ulaşan çekirdek küme içinde yeniden normalize edilip örnekleme yapılır.
- **C4 (Parsing başarısı için hangi parametre?)**: Öncelikle `format=SCHEMA` (yapısal kısıtlama) ve `temperature=0.0` (greedy/deterministik üretim); gerekiyorsa `num_ctx` yeterince büyük tutulmalı ki JSON kapanmadan kesilmesin.

---

## Bölüm D: Kuantizasyon ve Donanım

- **D1 (Kuantizasyon seviyesi)**: `qwen2.5:7b` modelinde **`Q4_K_M`** kullanıldı. `ollama show qwen2.5:7b` çıktısındaki `quantization: Q4_K_M` satırından doğrulandı.
- **D2 (4/5/8/16-bit farkları)**: Bit sayısı arttıkça ağırlık dosyası ve bellek ihtiyacı artar; hız ve doğruluk etkisi donanım ve modele bağlıdır, ölçülmelidir. 7B için yaklaşık ağırlık boyutları: `Q4_K_M` ~3.67 GiB, `Q5_K_M` ~4.48 GiB, `Q8_0` ~6.52 GiB, `F16` ~13.04 GiB (KV-cache dahil değildir). Bu projede aynı modelin bu quantization sürümleri arasında doğruluk/hız deneyi yapılmadı; dolayısıyla beklenen farkları anlat, ölçülmemiş sonuçları deney sonucu gibi sunma. Mevcut seçim `Q4_K_M` (~4.7 GB model dosyası), RTX 4060 8 GB VRAM'e KV-cache için alan bırakıyor.
- **D3 (7B 4-bit bellek hesabı)**:
  - $7 \times 10^9$ parametre $\times 0.5\text{ byte (4 bit)} = 3.5 \times 10^9\text{ byte} \approx \mathbf{3.26\text{ GiB}}$ (ondalık GB olarak $3.5\text{ GB}$).
  - Gerçek `Q4_K_M` karışık hassasiyetle ~4.5–4.8 bit/parametre kullanır: $7.6\text{B} \times 0.5625 \approx \mathbf{4.3\text{–}4.7\text{ GB}}$ (diskte 4.7 GB) + KV-cache/aktivasyonlar (~0.5–1 GB).
- **D4 (1B vs 8B)**: Bu projede 1B ve 8B modeller doğrudan karşılaştırılmadı. Yakın bir gösterge olarak 20 örnekte `llama3.2:3b` %80.0 sınıflandırma doğruluğu ve %50.8 Entity Partial F1; `qwen2.5:7b` ise %90.0 doğruluk ve %70.6 Entity Partial F1 verdi. Bu, daha büyük modelin bu örneklemde daha iyi olduğunu gösterir; 1B/8B sonucu olarak genellenmemelidir.
- **D5 (GPU VRAM yetmezse Ollama ne yapar?)**: Model katmanlarını sistem RAM'ine ve CPU'ya taşır (CPU offloading). PCIe/RAM bant genişliği VRAM'den çok daha yavaş olduğu için hız ciddi oranda düşer. `ollama ps` komutuyla GPU/CPU dağılım yüzdesi (ör. `100% GPU` vs `60%/40% CPU/GPU`) ve `nvidia-smi` ile VRAM kullanımı kontrol edilir.

---

## Bölüm E: Tokenizasyon

- **E1 (Türkçe neden daha fazla token?)**: Türkçe **sondan eklemeli (agglutinative)** bir dildir (tek köke çok sayıda ek gelir) ve BPE sözlüğü ağırlıklı olarak İngilizce/Çince alt-kelimelerle eğitilmiştir. Deneyimizde 5 paralel haber cümlesinde Türkçe **116 token**, İngilizce **69 token** tuttu (~**1.38x–2.00x** daha fazla).
- **E2 (`"kitaplarımızdan"` nasıl bölünür? — DENEY)**: `AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")` ile 4 parçaya bölündü:
  `['kit', 'ap', 'larımız', 'dan']` (Token ID'ler: `[8226, 391, 129545, 35155]`).

---

## Bölüm F: Prompt Stratejileri

- **F1 (0-shot vs 3-shot — DENEY)**: 20 örnekte Entity Partial F1 **%71.4 → %77.9** (+6.5 puan) yükseldi. Örnekler sınıf-dengeli olarak **development (`dev`)** setinden seçildi.
- **F2 (Örnek sırası değişirse — DENEY)**: Ters sırayla verdiğimizde Entity Partial F1 **%77.9 → %78.9** oldu (recency bias nedeniyle son örneğin biçimlendirme stili daha baskın oluyor).
- **F3 (Yanlış etiketli 3-shot — DENEY)**: 20 örnekte sınıf doğruluğu **%90.0** olarak kaldı; güçlü ön-eğitimli modeller (7B) metin sinyali açık olduğunda birkaç gürültülü etikete karşı direnç gösterebilir, fakat çıkış formatı/etiket uzayı örneklerden öğrenilir (Min et al., 2022).
- **F4 (İngilizce prompt vs Türkçe veri — DENEY)**: İngilizce sistem promptu `raw_json_rate = %100` ile format kuralına mükemmel uydu (Türkçe'de %0 idi), ancak Türkçe haber kategorisi doğruluğu hafif düştü (%90 → %85).
- **F5 (Önce reasoning, sonra JSON — DENEY)**: 20 örnekte sınıflandırma doğruluğu **%90.0 → %100.0**'a çıktı! Fakat metin başa geldiği için ham JSON parse %0 olur (temizleme gerekir) ve süre `1.03s -> 2.92s` uzar.
- **F6 (Sistem promptu optimizasyonu)**: Örnek sayısını, rol tanımını, negatif format kısıtlarını ve Türkçe varlık kuralını **validation/dev** seti üzerinde (`Macro-F1` + `Schema Validity` metriğiyle) optimize etmeliyiz; **test seti** üzerinde tuning yapmak data leakage / iyimser yanlılığa (overfitting to test) yol açar.

---

## Bölüm G: Klasik Yöntemlerle Karşılaştırma

- **G1 (TF-IDF + LogisticRegression LLM'i geçer mi? — DENEY)**: 500 eğitim örneğiyle TF-IDF+LR **%79.2** doğruluk alırken, 0-shot `qwen2.5:7b` **%85.8** aldı. Ancak 5.000+ etiketli eğitim örneği, sabit anahtar kelimeler ve çok düşük gecikme (<1 ms) gerektiğinde TF-IDF+LR LLM'i hem hızda hem doğrulukta geçebilir (fakat varlık çıkaramaz).
- **G2 (Sadece 10 etiketli örnek varsa — DENEY)**: Sınıf başına 2 örnekle (toplam 10 etiket) TF-IDF+LR **%30.8** doğrulukta çökerken, 0-shot/few-shot LLM **%85.8–%90.0** ile açık ara kazanır.
- **G3 (BoW vs TF-IDF — DENEY)**: 500 eğitim örneğinde TF-IDF **%79.2**, BoW (CountVectorizer) **%75.0** aldı. Farkı `"ve"`, `"bir"`, `"bu"`, `"için"`, `"dedi"`, `"yeni"` gibi yüksek frekanslı ama ayırt edici olmayan Türkçe durak/haber kelimeleri yaratır; TF-IDF bunların ağırlığını IDF ile düşürür.

