# MYZ307E Final Projesi — Proje Planı

**Konu:** MathWorks Challenge #193, *Speech Background Noise Suppression with Deep Learning*
**Yürütme:** Yunus Gökdemir (tek kişi) · **Süre:** 29 Kasım 2026 → ~12 Ocak 2027 (6 hafta + tampon)
**Dil/ortam:** Python + PyTorch, eğitim Colab GPU, kod bu repoda

---

## 0. Projenin tek cümlelik tezi

> Gerçek zamanlı çalışabilen, nedensel (causal) ve küçük bir ağ (DTLN, <1M parametre) ile klasik Wiener filtresini geçen bir gürültü bastırıcı eğitiyoruz. Asıl katkımız modelin kendisi değil, **değerlendirme**: giriş SNR'ına göre kırılım, görülmemiş gürültüde genelleme, temiz konuşmayı bozmama, gerçek zamanlılık ispatı ve dinleme testi. Önceki 4 çözümün hepsinde bu değerlendirme eksik.

---

## 1. Fizibilite deneyleri (29 Kasım, yapıldı)

Planı varsayıma değil ölçüme dayandırmak için, eğitime başlamadan önce elimizdeki gerçek veriyle bir ön çalışma yaptık:

- **Veri:** VoiceBank-DEMAND test setinden 193 gerçek temiz/gürültülü çift (konuşmacı p232).
- **Görülmemiş gürültü:** DEMAND dışı 5 gürültü (kuş/çiftlik, kafe, jet+şehir, kalem, dalga), −5…20 dB arasında karıştırılarak.
- **Karşılaştırılan sistemler:**
  - Gürültülü giriş (referans).
  - Klasik Wiener filtresi.
  - Yazarların DNS verisiyle eğittiği **hazır DTLN modeli**. Bu bizim modelimiz değil; ulaşılabilecek seviyeyi gösteren dış referans olarak kullanıyoruz.

Kod ve ham sonuçlar: [`docs/results/feasibility/`](results/feasibility/)

![feasibility](results/feasibility/feasibility.png)

| Sistem (VB-DEMAND p232, n=193) | PESQ-WB | STOI | SI-SDR (dB) |
|---|---:|---:|---:|
| Gürültülü giriş | 1.94 | 0.928 | 8.3 |
| Wiener (klasik) | 2.27 | 0.923 | 12.2 |
| DTLN (hazır, DNS-eğitimli) | 2.40 | 0.925 | 18.4 |

### Bulgular ve plana etkisi

| # | Bulgu | Plana etkisi |
|---|---|---|
| F1 | DTLN, Wiener'i her SNR diliminde açık farkla geçiyor (ΔSI-SDR: 14 → 5 dB, Wiener: 5 → 3 dB). | DTLN ana model olarak doğru seçim. Eğitebilirsek Wiener'i geçmek gerçekçi bir alt hedef. |
| F2 | **STOI neredeyse hiç artmıyor:** VB-DEMAND'da giriş STOI'si zaten 0.93 (tavan etkisi). Hem Wiener hem DTLN yüksek SNR'da STOI'yi düşürüyor; DTLN'de >15 dB diliminde −0.013. | STOI hikâyesini VB-DEMAND'da değil, **düşük SNR'lı görülmemiş gürültü setinde** anlatacağız. Yüksek SNR bozulmasını açık bir hedef olarak ölçeceğiz (bkz. H2). |
| F3 | **Temiz konuşmayı bozma:** temiz ses DTLN'den geçince PESQ 4.64'ten 3.97'ye, STOI 0.985'e düşüyor. Model gürültü olmayan girişi de "renklendiriyor". | Eğitime temiz→temiz ve yüksek SNR örnekleri ekleyeceğiz. Temiz-giriş testi kalıcı bir metrik olacak. |
| F4 | Görülmemiş gürültüde DNS-eğitimli DTLN çok sağlam: −5 dB'de SI-SDR −5 → +8.7 dB (Wiener: −1.7). | Sadece VB-DEMAND ile eğitilen modelimizin burada **düşmesini bekliyoruz** (DEMAND'da 10 civarı gürültü tipi var). Ana deney sorusu bu olacak: DNS gürültüsüyle augmentation farkı ne kadar kapatıyor? (H3) |
| F5 | Gerçek zamanlılık rahat: tek iş parçacığıyla frame başına ortalama 0.49 ms, p99 0.80 ms; bütçe 8 ms, RTF ≈ 0.06. | README'deki gerçek zamanlılık maddesi (Advanced #1) neredeyse bedava. Raspberry Pi'ya taşıma da makul bir stretch hedef. |
| F6 | **Sessiz hata:** streaming çıkışındaki 24 ms gecikme hizalanmadığında SI-SDR +18 dB yerine −27 dB çıktı. PESQ ise kendi içinde hizalama yaptığı için normal göründü. | Hizalama birim testi eklendi (`tests/`). Her yeni model önce bu testten geçecek. |

> **Kısıt:** Fizibilite verisi tek konuşmacıdan (p232) ve 193 kayıttan oluşuyor. Asıl test setinde 2 konuşmacı ve 824 kayıt var, kesin sayılar orada çıkacak.

---

## 2. Gereksinim matrisi (README → bizim çıktımız)

Öncelikler: **Z** = zorunlu (README'nin ana adımları), **D** = katma değer / fark yaratan, **S** = stretch (zaman kalırsa).

| # | README maddesi | Bizim karşılığımız | Öncelik | Faz |
|---|---|---|:-:|:-:|
| R1 | Literatür taraması | Rapor bölümü: klasik yöntemler (spektral çıkarma, Wiener/MMSE) → maske tabanlı DNN → RNNoise, DTLN, FullSubNet, kompleks modeller. Önceki 4 MathWorks çözümünün analizi. | Z | 1–5 |
| R2 | DNS Challenge verisini indir | Ana eğitim VoiceBank-DEMAND ile. DNS **gürültü** alt kümesi iki ayrı iş için: (a) eğitim augmentation, (b) görülmemiş gürültü test seti. İkisi arasında gürültü dosyası paylaşılmayacak. | Z | 1 |
| R3 | CNN/RNN ağı tasarla, STFT ön/son işleme | DTLN'yi PyTorch'ta sıfırdan yazıyoruz: 1. aşama STFT maskesi + LSTM, 2. aşama öğrenilmiş kodlayıcı + LSTM. | Z | 2 |
| R4 | Ağı eğit | Colab'da eğitim. Checkpoint'ler Drive'a, resume desteği olacak. | Z | 2–3 |
| R5a | Objektif değerlendirme | PESQ-WB, STOI/ESTOI, SI-SDR, DNSMOS (referanssız). Hepsi tek komutla çalışan `scripts/evaluate.py` üzerinden. | Z | 1→ |
| R5b | Subjektif (dinleyerek) değerlendirme | Kör dinleme testi, 10–15 kişi, ITU-T P.808 tarzı ACR puanlama (1–5). | Z | 5 |
| V1 | Varyasyon: uçtan uca (ham dalga) | DTLN'nin 2. aşaması zaten öğrenilmiş zaman-alanı dönüşümü. Raporda bunu "hibrit" olarak konumlarız. Tam uçtan uca bir model = S2. | D | 2 |
| V2 | Varyasyon: self-supervised (Noisy2Noisy) | Küçük bir deney: temiz hedef yerine ikinci bir gürültülü kopya ile eğitip farkı ölçmek. | S | 6 |
| A1 | Gerçek zamanlı çalışma | Frame başına süre (ortalama, p99), RTF, algoritmik gecikme (24 ms) tablosu. ONNX export + streaming çıkarım. | D | 3 |
| A2 | Gömülü hedef (Raspberry Pi) | Elinde Pi varsa ONNX ile ölçüm. Yoksa raporda yalnızca CPU tek çekirdek ölçümü. | S | 6 |
| A3 | Yankı giderme | DNS RIR'leri ile yankılı mini test seti. Önce sadece "model yankıda ne yapıyor" ölçümü; RIR ile eğitim ayrı bir stretch. | S | 6 |
| A4 | Kişiye özel bastırma | Kapsam dışı (raporda gelecek çalışma olarak geçer). | — | — |
| +1 | (Bizim ekimiz) SNR kırılım analizi | Her sistem için giriş SNR dilimlerine göre Δmetrik. Önceki çözümlerin göremediği yüksek SNR bozulmasını ortaya koyar. | D | 3 |
| +2 | (Bizim ekimiz) Temiz giriş testi | Temiz ses → model → PESQ/STOI kaybı. "Speech distortion" riskinin doğrudan ölçüsü. | D | 3 |
| +3 | (Bizim ekimiz) İstatistik | Eşleştirilmiş Wilcoxon testi + bootstrap %95 güven aralığı. "Fark gerçek mi?" sorusunun cevabı. | D | 4 |
| +4 | (Bizim ekimiz) Demo | Dosya yükle/kaydet → temizlenmiş sesi dinle (Gradio). Sunum için. | D | 5 |

---

## 3. Deney tasarımı

### 3.1 Sistemler

| Kod | Sistem | Amaç |
|---|---|---|
| S0 | Gürültülü giriş | Sıfır noktası |
| S1 | Wiener (DD + min. istatistik) | Klasik DSP baseline |
| S2 | DTLN, hazır (DNS 500 saat) | Dış referans (bizim eğittiğimiz model değil) |
| **S3** | **Bizim DTLN — yalnız VB-DEMAND** | Ana model, sade eğitim |
| **S4** | **Bizim DTLN — VB-DEMAND + temiz/yüksek SNR örnekleri** | F3'ün düzeltmesi |
| **S5** | **Bizim DTLN — S4 + DNS gürültü augmentation** | F4'ün düzeltmesi |
| S6 (stretch) | Kompleks maske modeli (ör. küçük bir DCCRN/CRN) | Faz duyarlılığı vs. boyut/gecikme kıyası |

S3 → S4 → S5 kademeli bir ablasyon: her adımda tek bir değişken değişiyor. Raporun omurgası bu tablo olacak.

### 3.2 Hipotezler (raporda sınanacak)

- **H1:** S3, VB-DEMAND test setinde PESQ ve SI-SDR'da Wiener'i istatistiksel olarak anlamlı biçimde geçer.
- **H2:** S4, S3'e göre >15 dB diliminde ΔSTOI'yi ve temiz-giriş PESQ'sunu iyileştirir; düşük SNR performansını belirgin biçimde düşürmez.
- **H3:** S3 görülmemiş gürültüde (DNS test alt kümesi) belirgin biçimde düşer; S5 bu farkın önemli bir kısmını kapatır.
- **H4:** Bizim modellerimiz tek CPU çekirdeğinde gerçek zamanlıdır: p99 < 8 ms ve RTF < 0.1.
- **H5:** Dinleme testinde objektif sıralama (S0 < S1 < S3/S5) korunur.

### 3.3 Kayıp fonksiyonu

Ana tercih, zaman alanında negatif SI-SDR:

$$
\mathcal{L}_{\text{SI-SDR}} = -10 \log_{10} \frac{\lVert \alpha s \rVert^{2}}{\lVert \alpha s - \hat{s} \rVert^{2}}, \qquad \alpha = \frac{\hat{s}^{\top} s}{\lVert s \rVert^{2}}
$$

Sorun: SI-SDR ölçekten bağımsız olduğu için model çıkış seviyesini öğrenmez. DTLN'nin orijinal makalesi bu yüzden ölçeğe duyarlı negatif SNR kaybı kullanıyor.

Önce orijinal kayıpla başlayacağız. Zaman kalırsa çok çözünürlüklü STFT genlik kaybı eklemeyi küçük bir ablasyon olarak deneriz (S).

### 3.4 Veri ayrımı

- **Eğitim:** VB-DEMAND 28 konuşmacılı eğitim seti. 2 konuşmacı **doğrulama** için ayrılacak (konuşmacı bazında, sızıntı olmasın diye).
- **Test (in-domain):** Resmi VB-DEMAND test seti (p232, p257, 824 kayıt). Literatürle kıyas yalnızca burada yapılır.
- **Test (görülmemiş gürültü):**
  - VB test konuşmaları + augmentation'da **hiç kullanılmamış** DNS gürültü dosyaları.
  - −5, 0, 5, 10, 15, 20 dB'de karıştırılmış, tek seferlik ve sabit tohumla üretilmiş.
  - Dosya listesi repoda saklanacak.
- **Örnekleme hızı:** Her şey 16 kHz. VB-DEMAND 48 kHz geliyor, bir kez yeniden örnekleyip Drive'da saklayacağız.

### 3.5 Gerçek zamanlılık tanımı

32 ms pencere (512 örnek) ve 8 ms kaydırma (128 örnek) ile her frame'in işlenmesi için zaman bütçesi:

$$
T_{\text{bütçe}} = \frac{128}{16000}\,\text{s} = 8\ \text{ms}, \qquad \text{RTF} = \frac{T_{\text{işlem}}}{T_{\text{ses}}} < 1
$$

Algoritmik gecikme pencere − kaydırma = 384 örnek = 24 ms. Bu değer, DNS Challenge gerçek zamanlı kategorisinin 40 ms gecikme sınırının altında.

---

## 4. Muhtemel senaryolar ve riskler

| # | Senaryo | Olasılık | Belirti | Önlem / B planı |
|---|---|:-:|---|---|
| R-1 | VB-DEMAND'de STOI tavanda; STOI farkları anlamsız çıkar | Yüksek (ölçüldü, F2) | Δ < 0.01 | STOI'yi görülmemiş gürültüde ve düşük SNR'da raporla. ESTOI'yi de ekle. |
| R-2 | Model temiz ve yüksek SNR girişte sesi bozar | Yüksek (ölçüldü, F3) | Temiz-giriş PESQ < 4.2 | S4 augmentation, gain floor, temiz-giriş metriğini doğrulama setinde izle. |
| R-3 | VB-only model görülmemiş gürültüde çöker | Orta–yüksek | OOD SI-SDR ≪ S2 | S5 (DNS gürültüsü). Bu senaryonun kendisi zaten raporlanacak bir bulgu. |
| R-4 | Streaming ile offline çıktı farklı (durum/hizalama hatası) | Orta (bir kez yaşandı, F6) | Streaming metrikleri offline'dan düşük | Hizalama testi + streaming/offline eşitlik testi (< 1e-4 fark). |
| R-5 | Colab oturumu kopar, GPU kotası biter | Yüksek | Eğitim yarıda kalır | Her epoch'ta Drive'a checkpoint + resume. Gerekirse modeli küçültüp CPU'da kısa koşu. |
| R-6 | DNS indirmesi çok büyük ve yavaş | Orta | Saatlerce indirme | Yalnızca gürültü klasörünün bir kısmını çek (birkaç GB). Konuşma için VB yeterli. |
| R-7 | Eğitim yakınsamaz, PESQ Wiener'in altında kalır | Düşük–orta | Doğrulama kaybı plato | DTLN makalesindeki hiperparametrelere dön, küçük bir alt kümede overfit testiyle hatayı ayıkla. |
| R-8 | Dinleme testine yeterli katılımcı çıkmaz | Orta | < 8 kişi | Kısa form (8 senaryo × 4 sistem ≈ 10 dk), arkadaş ve sınıf grubu. Sonuçları güven aralığıyla dürüstçe raporla. |
| R-9 | PESQ ile SI-SDR çelişir (biri artar, diğeri düşer) | Orta | Sıralama değişir | Çoklu metrik + dinleme testi. Çelişkiyi raporda tartış; gizleme. |
| R-10 | Zaman yetmez | Düşük (6 hafta) | Faz gecikmesi | Stretch maddeleri sırayla düşer. Z ve D maddeleri 4. haftada bitmiş olacak. |

---

## 5. Yol haritası

| Hafta | Tarih | İş | Bitti sayılma ölçütü |
|---|---|---|---|
| **0** | 29–30 Kas | Fizibilite, plan, repo iskeleti | ✅ Bu doküman + testler geçiyor |
| **1** | 1–7 Ara | Colab ortamı, VB-DEMAND indir + 16 kHz, DNS gürültü alt kümesi, OOD test setini üret, S0/S1/S2'yi tam test setinde koş | `results/baselines/summary.md` (824 kayıt) |
| **2** | 8–14 Ara | PyTorch DTLN + veri yükleyici + eğitim döngüsü, küçük alt kümede overfit testi, ilk S3 eğitimi | S3 doğrulama PESQ > Wiener |
| **3** | 15–21 Ara | S4 ve S5 eğitimleri, ONNX export, streaming eşitlik testi, latency ölçümü | Ana karşılaştırma tablosu + SNR kırılım grafikleri |
| **4** | 22–28 Ara | İstatistik testleri, spektrogram görselleri, hata analizi (en kötü 10 dosya), dinleme testi formunu hazırla | Tüm Z+D sonuçları donmuş |
| **5** | 29 Ara – 4 Oca | Dinleme testi, Gradio demo, rapor taslağı | Rapor v1 |
| **6** | 5–11 Oca | Stretch (S6 / RIR / Pi / Noisy2Noisy), rapor ve sunum son hali | Teslim |
| tampon | 12 Oca → | — | — |

---

## 6. Çalışma düzeni

### Repo, Colab ve Drive arasındaki iş bölümü

```
GitHub repo (kaynak gerçek)     Colab (sadece koşturucu)           Google Drive (büyük dosyalar)
  src/  scripts/  tests/   --->  git clone + pip install      --->   data/ (VB, DNS, 16 kHz)
  docs/  results/*.md|csv  <---  sonuç özetleri (küçük)       <---   checkpoints/  runs/
```

- **Kod Colab'da düzenlenmez.** Kod repoda yazılır; notebook sadece repoyu klonlar, Drive'ı bağlar ve `scripts/...` komutlarını çalıştırır. Böylece Colab hücreleri ile repo hiçbir zaman ayrışmaz.
- **Neyin nerede durduğu:**
  - Git'e yalnızca küçük sonuçlar girer: `summary.md`, `rows.csv`, grafikler.
  - Ses dosyaları, checkpoint'ler ve ONNX modelleri Drive'da durur (`.gitignore` bunu zorluyor).
- **Colab'dan push gerekirse:** Sadece bu repoya yetkili, ince taneli bir GitHub token'ı Colab Secrets'ta saklanır; notebook'a asla yazılmaz.

### Agent kullanımı

Paralel bir agent ekibi **kurmuyoruz**. Gerekçeler:

- İşler sıralı ve birbirine bağımlı: veri → model → eğitim → değerlendirme.
- Tek bir kod tabanında tutarlılık önemli.
- Paralel agent'lar kendi bağlamlarını sıfırdan kurdukları için hem maliyetli hem hataya açık.

Tek istisna: **kilometre taşlarında bağımsız bir denetçi** (hafta 1 sonu, hafta 3 sonu, rapor öncesi). Süreci görmemiş ayrı bir agent metrik kodunu, veri sızıntısı riskini ve rapordaki iddiaları sonuçlara karşı kontrol eder. Böylece "kendi işini kendi notlama" sorunu ortadan kalkar.

---

## 7. Rapor iskeleti (şimdiden)

1. Giriş ve motivasyon (README #193)
2. İlgili çalışmalar + önceki 4 MathWorks çözümünün eleştirel analizi
3. Yöntem: Wiener, DTLN mimarisi, kayıp fonksiyonu, augmentation
4. Deney düzeni: veri ayrımları, metrikler, istatistik, dinleme testi protokolü
5. Sonuçlar: ana tablo, SNR kırılımı, temiz-giriş testi, görülmemiş gürültü, gerçek zamanlılık
6. Tartışma: başarısız denemeler, metrik çelişkileri, sınırlar
7. Sonuç ve gelecek çalışma (kişiye özel bastırma, gömülü dağıtım)
