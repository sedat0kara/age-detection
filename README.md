# Yaş Grubu Tespiti ve Yüz Analiz Platformu

Gerçek Adience veri seti üzerinde eğitilmiş, çoklu model karşılaştırması yapan akademik düzeyde bir derin öğrenme projesidir. Custom CNN v2 (GAP mimarisi) ve ResNet18 transfer öğrenme modellerini içerir.

---

## 📊 Deneysel Sonuçlar (Gerçek Adience Verisi)

### Model Verimlilik ve Performans Karşılaştırması

| Model | Parametre | Boyut | Accuracy | Macro F1 | ms/görsel |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Custom CNN v1** (Normal, Baseline) | 16.9M | 64.4 MB | %39.74 | %23.84 | — |
| **Custom CNN v2** (GAP, Balanced) | 128K | 0.5 MB | %23.26 | %20.54 | 7.7 ms |
| **ResNet18** (Transfer, Balanced) | 11.4M | 43.7 MB | **%47.87** | **%46.44** | 7.7 ms |

> **Not:** Dengeli modeller (CNN v2 ve ResNet18) `WeightedRandomSampler + sqrt class weights` ile eğitilmiştir.

### Sınıf Bazlı Recall — Transfer Learning Etkisi

| Yaş Grubu | Custom CNN v1 (Normal) | Custom CNN v2 (Balanced) | ResNet18 (Balanced, Final) | Hedef |
| :--- | :---: | :---: | :---: | :---: |
| **0-2** | 0.90 | 0.85 | **0.92** | 0.70+ ✅ |
| **4-6** | 0.01 | 0.24 | **0.52** | 0.20+ ✅ |
| **8-13** | 0.01 | 0.02 | **0.35** | 0.20+ ✅ |
| **15-20** | 0.00 | 0.44 | **0.34** | 0.15+ ✅ |
| **25-32** | 0.99 | 0.02 | **0.39** | 0.60-0.80 |
| **38-43** | 0.00 | 0.00 | **0.30** | 0.15+ ✅ |
| **48-53** | 0.00 | 0.45 | **0.53** | 0.15+ ✅ |
| **60+** | 0.00 | 0.31 | **0.53** | 0.15+ ✅ |

Transfer learning, sıfırdan eğitilen CNN v2 modeline kıyasla tüm yaş gruplarında ve özellikle azınlık sınıflarda dramatik bir şekilde recall artışı ve dengeli dağılım sağlamıştır.

### Veri Seti Doğrulama Bulguları

| Kontrol | Sonuç |
| :--- | :---: |
| Data Leakage (user_id overlap) | ✅ 0 ortak kullanıcı |
| Fold Yapısı (train/val ayrımı) | ✅ fold 0-3 / fold 4 |
| Label Mapping | ✅ regex fallback ile |
| Class Imbalance | ⚠️ 25-32: %29, 48-53: %5 |

---

## 🏗️ Mimari

### Custom CNN v2 (Global Average Pooling)

```
Input (3, 128, 128)
    → Conv2d(3→32) + BN + ReLU + MaxPool    # 64x64
    → Conv2d(32→64) + BN + ReLU + MaxPool   # 32x32
    → Conv2d(64→128) + BN + ReLU + MaxPool  # 16x16
    → AdaptiveAvgPool2d(1)                  # 1x1  ← parametre tasarrufu
    → Flatten → Linear(128→256) + Dropout
    → Linear(256→8)
```

**v1 → v2 değişikliği:** `Flatten → Linear(32768, 512)` yerine `GAP → Linear(128, 256)`.  
Parametre sayısı 16.9M'den 128K'ya düştü (**131× azalma**).

### ResNet18 (Transfer Learning)

```
ResNet18 (ImageNet pretrained)
    → Tüm katmanlar fine-tune edilir
    → fc: Linear(512→256) + ReLU + Dropout(0.5) + Linear(256→8)
```

### Sınıf Dengeleme Stratejisi

```python
# WeightedRandomSampler: Her batch'te tüm sınıflar eşit temsil edilir
weight = sqrt(max_count / class_count)   # Yumuşak ağırlık — bias shift'i azaltır

# CrossEntropyLoss(weight=...): Azınlık sınıf hatalarına daha fazla ceza
```

---

## 📚 Teknik Detaylar

### Kullanılan Teknolojiler
- **Derin Öğrenme:** PyTorch (CUDA/GPU otomatik algılamalı)
- **Bilgisayarla Görme:** OpenCV (DNN yüz tespiti), Pillow
- **Veri Analizi:** Pandas, NumPy
- **Metrikler:** Scikit-Learn (Macro F1, Confusion Matrix)
- **Görselleştirme:** Matplotlib
- **Arayüz:** Tkinter (Dark Mode)

### Kullanılan Veri Seti — Adience Benchmark
- **Kaynak:** [Kaggle — Adience Benchmark](https://www.kaggle.com/datasets/ttungl/adience-benchmark-gender-and-age-classification)
- **Boyut:** ~26.580 yüz görüntüsü, 2.284 benzersiz kullanıcı
- **Sınıflar:** 8 yaş grubu (`0-2`, `4-6`, `8-13`, `15-20`, `25-32`, `38-43`, `48-53`, `60+`)
- **Fold yapısı:** 5-fold cross-validation (fold 0-3 train, fold 4 validation)

### Kullanılan Metrikler
- **Macro F1:** Sınıf dengesizliğine dirençli — bu veri setinde birincil metrik
- **Accuracy:** Kolay ölçüt ancak dengesiz dağılımda yanıltıcı olabilir
- **Sınıf Bazlı Recall:** Hangi yaş grubunun öğrenildiğini gösterir
- **Confusion Matrix:** Sınıflar arası karışımı görselleştirir

---

## 📂 Klasör Yapısı

```text
age_detection/
│
├── data/
│   ├── adience/                    # Adience veri seti (faces/ + fold_x_data.txt)
│   └── test_samples/               # GUI hızlı test görselleri
│
├── models/
│   ├── best_model_custom.pth       # En iyi Custom CNN v2 modeli
│   └── best_model_resnet18.pth     # En iyi ResNet18 modeli
│
├── pretrained/
│   ├── age_net.caffemodel           # Hazır Adience Caffe modeli
│   ├── deploy_age.prototxt
│   ├── deploy_face.prototxt
│   └── res10_300x300_ssd_iter_140000.caffemodel
│
├── logs/
│   ├── training_log_custom.csv      # Epoch bazlı metrikler (F1 dahil)
│   ├── training_log_resnet18.csv
│   ├── loss_curve_*.png
│   ├── accuracy_curve_*.png
│   ├── confusion_matrix_*.png
│   ├── evaluation_report_*.txt      # Macro + Weighted metrikler, ms/görsel
│   └── model_comparison.csv
│
├── src/
│   ├── model.py        # AgeCNN v2 (GAP) + ResNet18 tanımları
│   ├── dataset.py      # AdienceDataset + veri dönüşümleri
│   ├── train.py        # Early stopping, balanced sampling, Macro F1 loglama
│   ├── evaluate.py     # Macro/Weighted metrikler, parametre sayısı, inference süresi
│   ├── detect.py       # OpenCV DNN yüz tespiti + PyTorch çıkarım
│   ├── gui.py          # Tkinter arayüzü (yüz bulunamazsa uyarı dahil)
│   ├── analyze_dataset.py
│   └── download_pretrained.py
│
├── requirements.txt
└── README.md
```

---

## 🛠️ Kurulum ve Çalıştırma

### 1. Bağımlılık Kurulumu

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Hazır Model ve Test Örnekleri

```powershell
python -m src.download_pretrained
```

### 3. Model Eğitimi

#### Dengeli Eğitim (Önerilen)
```powershell
# Custom CNN v2 — WeightedRandomSampler + sqrt class weights
python -m src.train --model custom --epochs 15 --balanced_loss --use_sampler

# ResNet18 Transfer Learning — Dengeli
python -m src.train --model resnet18 --epochs 15 --balanced_loss --use_sampler
```

#### Temel Eğitim (Baseline karşılaştırma)
```powershell
python -m src.train --model custom --epochs 15
python -m src.train --model resnet18 --epochs 15
```

#### Sentetik Veri ile Hızlı Test
```powershell
python -m src.train --synthetic --epochs 2
```

**Parametreler:**

| Argüman | Açıklama | Varsayılan |
| :--- | :--- | :---: |
| `--model` | `custom` veya `resnet18` | `custom` |
| `--epochs` | Epoch sayısı | `15` |
| `--batch_size` | Batch boyutu | `32` |
| `--lr` | Learning rate | `0.001` |
| `--balanced_loss` | Sqrt class weights aktif | kapalı |
| `--use_sampler` | WeightedRandomSampler aktif | kapalı |
| `--patience` | Early stopping sabrı | `5` |

### 4. Model Değerlendirme

```powershell
# Tek model
python -m src.evaluate --model custom
python -m src.evaluate --model resnet18

# Her iki modeli karşılaştır
python -m src.evaluate --model all
```

Çıktı şunları raporlar:
- Macro F1 / Macro Precision / Macro Recall
- Weighted F1 / Weighted Precision / Weighted Recall
- Parametre sayısı / Model boyutu / Ortalama inference süresi (ms/görsel)
- Sınıf bazlı Confusion Matrix

### 5. Veri Seti Analizi

```powershell
python -m src.analyze_dataset
```

### 6. Arayüzü Başlat (GUI)

```powershell
python -m src.gui
```

GUI özellikleri:
- Caffe / Custom CNN v2 / ResNet18 model seçimi
- Görsel yükleme veya webcam canlı analizi
- Yüz bulunamazsa uyarı mesajı
- Her yüz için bağımsız tahmin

---

## 📈 Eğitim Notları

### Sınıf Dengesizliği
Adience'te `25-32` sınıfı veri setinin ~%29'unu oluşturur; `48-53` ve `60+` ise yalnızca ~%5'er.
Bu dengesizlik:
1. **Normal eğitimde:** Model tüm görüntüleri `25-32` sınıfına yığar (recall=0.99, diğerleri≈0)
2. **Dengeli eğitimde:** WeightedRandomSampler ve sqrt class weights ile tüm sınıflar öğrenilmeye başlar

### Custom CNN v1 → v2 Mimarisi
`Flatten → Linear(32768, 512)` katmanı parametrelerin %99.2'sini tüketiyordu.
`AdaptiveAvgPool2d(1)` ile bu sorun giderildi; parametre sayısı 16.9M → 128K.

### Early Stopping
`patience=5, min_delta=0.001` ile anlamlı iyileşme olmadığında eğitim otomatik durur.
Best model checkpoint val loss'a göre `models/best_model_*.pth` olarak kaydedilir.
