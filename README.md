# E-Ticaret Sepet Tutarı Tahmini

Bu proje, gerçek e-ticaret işlem verisinden sepet tutarını leakage oluşturmadan tahmin eder.

## Veri seti

Birincil kaynak, [UCI Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail) veri setidir: Birleşik Krallık merkezli çevrimiçi perakendecinin anonimleştirilmiş gerçek işlem kayıtlarıdır.

- 541.909 ham işlem satırı
- İptal, negatif adet/fiyat ve müşteri bilgisi olmayan kayıtlar çıkarıldı
- 18.532 geçerli fatura seviyesinde gözlem
- Hedef: `basket_amount`

Ham Excel dosyası Git'e eklenmez. Fatura seviyesindeki veri aşağıdaki komutla oluşturulur:

```powershell
python -m src.prepare_uci_online_retail
```

Ek olarak, farklı hedefi ve para ölçeği olan 25.000 satırlık Indian E-Commerce veri seti yerelde tutulur, ancak geçersiz bir birleşim yaratmamak için birincil veriyle satır bazında birleştirilmez.

## Leakage önlemleri

- Eğitim/test bölmesi zaman sırasına göre %80/%20 yapılır.
- CV, zaman serisi bölmesi ile yalnızca eğitim döneminde yapılır.
- Eksik değer doldurma, ölçekleme ve encoding pipeline içinde eğitim verisine fit edilir.
- Hedefe doğrudan katkı yapan ürün adet/fiyat satırları fatura tutarını hesaplamak için kullanılmaz.
- Müşteri geçmişi, yalnızca ilgili faturadan önceki işlemlerden türetilir.

UCI yalnızca tamamlanmış siparişleri içerir; sıfır tutar bulunmadığından two-stage sınıflandırma atlanır ve doğrudan regresyon uygulanır.

## Modeller ve özellikler

Hedef `log1p(basket_amount)` ile dönüştürülür ve tahminler `expm1` ile özgün ölçeğe geri alınır. Robust L1/MAE kayıplı `XGBRegressor`, zaman serisi CV ve küçük bir hiperparametre ızgarası ile eğitilir. Özellikler: ülke, fatura zamanından türetilen gün/saat/ay/mevsim alanları, müşterinin önceki sipariş sayısı, önceki ortalama sepeti, son üç sipariş ortalaması, geçmiş sepet standart sapması, son siparişten geçen gün ve ilk sipariş bayrağıdır.

## Çalıştırma

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m src.prepare_uci_online_retail
python main.py
```

PyCharm'da hazırlama komutunu bir kez çalıştırdıktan sonra `main.py` dosyasını doğrudan çalıştırabilirsiniz.

## Doğrulanmış sonuçlar

Kronolojik testte en iyi model `XGBoost (log1p + L1 objective)` oldu.

| Değerlendirme | MAE | RMSE | R² |
| --- | ---: | ---: | ---: |
| Baseline (eğitim medyanı) | 304,58 | 977,70 | -0,029 |
| Final regresyon sistemi | 260,38 | 883,67 | 0,159 |

Model MAE'yi %14,5, RMSE'yi %9,6 iyileştirdi ve pozitif R² elde etti. Log dönüşümü tipik faturaları daha iyi tahmin etmek için seçildi; önceki Ridge denemesi daha yüksek R² üretmiş olsa da MAE'si daha yüksekti. Sağ kuyruklu, yüksek tutarlı gerçek faturalar silinmedi.

## Çıktılar

- `reports/metrics.json`: final metrikler
- `reports/figures/`: EDA ve gerçek–tahmin grafikleri
- `models/`: kayıtlı preprocessing ve model nesneleri

## B2B / B2C iki-model mimarisi

Varsayılan `main.py` çalıştırması faturaları geçmiş müşteri profiline göre yönlendirir. Segment etiketi, yalnızca önceki siparişlerdeki en yüksek ürün adedi veya geçmiş ortalama sepet tutarı ile belirlenir; ilk siparişler B2C'ye gider. B2C ve B2B için ayrı log1p + L1 XGBoost modelleri kaydedilir.

| Test segmenti | Gözlem | MAE | RMSE | R² |
| --- | ---: | ---: | ---: | ---: |
| B2C | 2.770 | 212,28 | 3.207,83 | 0,002 |
| B2B | 937 | 485,88 | 1.108,37 | 0,263 |
| Toplam | 3.707 | 281,44 | 2.828,38 | 0,019 |

Toplam sistem, aynı test dönemi baseline MAE'si olan `326,18` değerini geçmiştir. Ayrıntılı çıktı `reports/dual_model_metrics.json` dosyasındadır.
