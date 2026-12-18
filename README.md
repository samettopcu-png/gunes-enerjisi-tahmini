# Güneş Enerjisi Tahmini

Nguyen vd. (2025), PLOS ONE makalesinin tekrarı ve "saat + ay" geliştirmesi.
Veri: Williams ve Wagner (2019), "Northern Hemisphere Horizontal Photovoltaic Power Output Data for 12 Sites", Mendeley Data. Hedef: panel gücü (PolyPwr, W).

Makaleyle uyumlu kalındı: aynı veri seti, aynı 5 model (GB, XGBoost, KNN, LightGBM, CatBoost),
aynı ölçütler (R², RMSE, MAE), aynı %70 / %30 bölme. Makalede olmayan her şey
**"makaleye ek / bizim katkımız"** olarak etiketlendi.

## Klasörler
- `src/ortak.py`: veri yükleme, ölçütler (R², RMSE, MAE), 5 model
- `src/makale_tekrari.py`: makalenin 5 modeli, yalnızca hava sütunlarıyla (makale tekrarı)
- `src/makale_olcekleme.py`: ölçekleyiciyi train+test birlikte fit etmenin etkisi (ek kontrol)
- `src/gelistirme.py`: hava + saat + ay denemesi, CatBoost modelini kaydeder (bizim katkımız)
- `src/shap_analizi.py`: SHAP analizi, tek komutla tüm grafik ve CSV'leri üretir (bizim katkımız)
- `src/dongusel.py`: saat/ay için sin/cos kodlaması karşılaştırması (bizim katkımız)
- `src/grup_cv.py`: konuma göre gruplu CV, yani modelin hiç görmediği konumda test (bizim katkımız)
- `src/konum_hata.py`: konum bazlı hata analizi (bizim katkımız)
- `app/demo.py`: kaydırıcılı demo (Streamlit)
- `sonuclar/`: sonuç tabloları (CSV) ve grafikler
- `veri-....zip`: train.csv ve test.csv (%70 / %30 bölünmüş veri)

## Çalıştırma
1. `veri-....zip` dosyasını çıkarın; proje klasöründe `veri/train.csv` ve `veri/test.csv` olmalı.
2. Kütüphaneleri kurun:
   ```
   pip install -r requirements.txt
   ```
3. Makale tekrarı (isteğe bağlı):
   ```
   python -m src.makale_tekrari --veri veri
   python -m src.makale_olcekleme --veri veri
   ```
4. Geliştirme ve modeli üretme (demo için gerekli):
   ```
   python -m src.gelistirme --veri veri
   ```
5. Ek analizler (isteğe bağlı):
   ```
   python -m src.shap_analizi --veri veri
   python -m src.dongusel --veri veri
   python -m src.grup_cv --veri veri
   python -m src.konum_hata --veri veri
   ```
6. Demo:
   ```
   python -m streamlit run app/demo.py
   ```

## Sonuçlar

### Rastgele %70 / %30 bölme, varsayılan ayar (test R²)
| | Yalnız hava | Hava + saat + ay |
|---|---|---|
| CatBoost | 0,551 | 0,662 |
| LightGBM | 0,553 | 0,653 |
| XGBoost | 0,533 | 0,639 |
| GB | 0,535 | 0,625 |
| KNN | 0,470 | 0,572 |

### Yeni konum testi: konuma göre gruplu 5 katlı CV (bizim katkımız)
Model, test edilen konumu eğitimde hiç görmez. Katlar arası dağılım büyüktür.
Tablodaki değer: 5 katın R² ortalaması ± std (std, n'e bölünerek hesaplandı).
| | Yalnız hava | Hava + saat + ay |
|---|---|---|
| GB | 0,372 ± 0,075 | 0,454 ± 0,101 |
| LightGBM | 0,333 ± 0,079 | 0,446 ± 0,124 |
| CatBoost | 0,333 ± 0,081 | 0,427 ± 0,138 |
| XGBoost | 0,288 ± 0,060 | 0,356 ± 0,168 |
| KNN | 0,218 ± 0,147 | 0,312 ± 0,151 |

Rastgele bölme, yeni konumdaki performansı olduğundan iyi gösterir.

**Tanımlar** (`src/grup_cv.py` başlığında da yazılı):
- `R2_kat_ort`: her katta (o katın test konumlarında) ayrı R², 5 değerin ortalaması.
- `R2_kat_std`: bu 5 R²'nin standart sapması, n'e bölünerek (ddof=0). `R2_kat_std_n1`: n−1'e bölünerek (ddof=1).
  Not: `dongusel_5seed.csv` içindeki `R2_std` ise pandas varsayılanıyla n−1'e bölünür.
- `R2_havuz`: 5 katın tüm tahminleri (21.045 satır) birleştirilip tek R². Payda tüm verinin varyansıdır, kat R²'de ise yalnız o katın varyansı;
  bu yüzden `R2_havuz` genelde `R2_kat_ort`'tan yüksek çıkar (bizde +0,04 ile +0,06). Bu bir tanım farkıdır.
- Ayar: varsayılan ayar (`modeller()`), random_state 42, ayarlama yok. KNN'de ölçekleyici her katta yalnız o katın eğitim kısmına uyar.
- Veri: train + test birleşik (21.045 satır). `GroupKFold(5)`, karıştırma yok (deterministik; katlar kütüphane sürümüne göre değişebilir,
  sürüm `grup_cv.py` çıktısında yazılıdır).

**Hangi konum hangi katta test tarafında kaldı** (`sonuclar/grup_cv_kat_konum.csv`):
| Kat | Konumlar | Satır |
|---|---|---|
| 1 | Kahului, Offutt, Travis | 4568 |
| 2 | Camp Murray, MNANG, Peterson | 4533 |
| 3 | Grissom, USAFA | 4060 |
| 4 | Hill Weber, Malmstrom | 3901 |
| 5 | JDMT, March AFB | 3983 |

Konum başına hata: `sonuclar/konum_hata_analizi.csv` (`src/konum_hata.py`).

### Döngüsel saat/ay kodlaması (bizim katkımız)
Periyotlar: Hour için 24 (`sin(2π·Hour/24)`, `cos(2π·Hour/24)`), Month için 12 (`sin(2π·Month/12)`, `cos(2π·Month/12)`).
Veride Hour yalnız 10–15 arası (dairenin yaklaşık %21'lik yayı), yani gece yarısı dönmesi bu veride hiç kullanılmaz; Month tam yılı kapsar.
Ağaç modellerinde düz Hour+Month'a göre fark en fazla +0,003 R² (pratikte fark yok); KNN'de −0,007.
Bu yüzden demo ve ana sonuçlarda düz Hour+Month kullanıldı. 5 seed'de std yalnız CatBoost için anlamlıdır (0,0006);
GB, XGBoost ve LightGBM varsayılan ayarda deterministik olduğundan std 0 çıkar.

### Ölçekleyici deneyi
StandardScaler'ı train+test birlikte fit etmek test R²'yi en fazla 0,003 değiştirdi (ihmal edilebilir).
Makale bu adımın sırasını açıkça belirtmediği için "makale tarzı" yöntem bizim varsayımımızdır.

### SHAP analizi (bizim katkımız)
**Nasıl hesaplandı:** CatBoost, varsayılan ayar (ayarsız), random_state 42. Eğitim setinde (14.731 satır) eğitildi,
SHAP değerleri test setinde (6.314 satır) `shap.TreeExplainer` ile hesaplandı. Birim watt. Ayrıntılar: `sonuclar/shap_bilgi.csv`.

İki girdi kümesi için ayrı çalışır: `hava` (6 girdi; makale de 6 girdiyle çalıştığı için adil karşılaştırma budur)
ve `hava_saat_ay` (8 girdi). Makalenin SHAP değerleri proje ekibinin makaleden aktardığı sayılardır.

**Yalnız hava, makaleyle karşılaştırma (ortalama |SHAP|, W):**
| Girdi | Bizim | Sıra | Makale | Sıra |
|---|---|---|---|---|
| AmbientTemp | 3,115 | 1 | 3,22 | 1 |
| Cloud.Ceiling | 1,257 | 2 | 0,97 | 3 |
| Pressure | 1,151 | 3 | 0,83 | 4 |
| Humidity | 0,974 | 4 | 1,04 | 2 |
| Wind.Speed | 0,566 | 5 | 0,57 | 5 |
| Visibility | 0,149 | 6 | 0,12 | 6 |

Sıcaklık ilk, görüş son, rüzgar 5. sırada (ikisinde de aynı); ortadaki üç girdinin sırası değişiyor.
Bizim eğitimimiz varsayılan ayarlı olduğundan mutlak değerlerden çok sıralar karşılaştırılmalıdır.

**Hava + saat + ay (bizim geliştirmemiz), sıra:** AmbientTemp (2,532), Month (1,747), Cloud.Ceiling (1,548),
Pressure (1,173), Hour (1,077), Humidity (0,719), Wind.Speed (0,417), Visibility (0,115).
Month'un PolyPwr ile doğrusal korelasyonu yaklaşık 0 (−0,011) ama SHAP önemi 2. sırada: etkisi doğrusal değildir.
SHAP modelin neye baktığını gösterir, neden-sonuç göstermez.

**Çıktılar (`sonuclar/`):** `shap_<küme>_beeswarm.png`, `shap_<küme>_bar.png`, `shap_<küme>_onem.csv`,
bağımlılık grafikleri `shap_<küme>_bagimlilik_<girdi>.png` (hava: AmbientTemp, Humidity;
hava_saat_ay: AmbientTemp, Humidity, Month, Hour, Cloud_Ceiling) ve `shap_bilgi.csv`.
`<küme>` = `hava` veya `hava_saat_ay`.

## Notlar
- Tek bir model tüm konumlarla eğitildi; konum girdi değildir.
- Ölçümler yalnızca 10:00–15:45 arasında; demo bu aralığın dışında güvenilir değildir.
- Birimler (sıcaklık, rüzgar, görüş, basınç, bulut tavanı) veri setinde açıkça yazmıyor; bizim çıkarımımızdır.
- `Cloud.Ceiling = 722` değeri "bulut yok" kodudur (değerlerin yaklaşık %68'i).
