# Yaş Grubu Tespiti ve Yüz Analiz Platformu (Deep Learning)

Bu proje, bir kişinin tek bir yüz fotoğrafından yaş grubunu derin öğrenme (Convolutional Neural Networks - CNN) yöntemleriyle tahmin etmeyi amaçlayan akademik düzeyde bir bilgisayarla görme projesidir. Adience veri seti üzerinde eğitilmiş modeller ve transfer öğrenme (ResNet18) kıyaslamalarını içerir.

---

## 📚 Akademik ve Teknik Özeti

### Kullanılan Teknolojiler
*   **Programlama Dili:** Python 3.12+
*   **Derin Öğrenme Kütüphanesi:** PyTorch (Grafik işlemci hızlandırması için otomatik CUDA/GPU algılamalı)
*   **Bilgisayarla Görme ve Yardımcı Araçlar:** OpenCV Python (DNN Modülü), Pillow (PIL)
*   **Veri Analizi ve Loglama:** Pandas, NumPy
*   **Grafik ve Hata Matrisi Görselleştirme:** Matplotlib
*   **Performans Değerlendirme:** Scikit-Learn (Metrik hesaplamaları)
*   **Kullanıcı Arayüzü (GUI):** Tkinter (Modern Dark Mode tasarımı)
*   **İlerleme Takibi:** tqdm

### Kullanılan Veri Seti (Adience Benchmark)
*   **Veri Seti Adı:** Adience Face Dataset ( benchmark for gender and age classification)
*   **Toplam Görsel Sayısı:** Yaklaşık 26.580 yüz görüntüsü (2.284 benzersiz kullanıcı)
*   **Problem Türü:** 8 Sınıflı Yaş Grubu Sınıflandırması (Classification)
*   **Sınıf Aralıkları (Yaş Grupları):**
    1.  `0-2` (Bebek)
    2.  `4-6` (Çocuk)
    3.  `8-13` (İlk gençlik)
    4.  `15-20` (Ergen)
    5.  `25-32` (Genç yetişkin)
    6.  `38-43` (Yetişkin)
    7.  `48-53` (Orta yaş)
    8.  `60+` (Yaşlı)

### Kullanılan Performans Metrikleri
*   **Accuracy (Doğruluk):** Doğru tahmin edilen yaş gruplarının toplam test örneklerine oranı.
*   **Precision (Hassasiyet):** Belirli bir yaş grubu olarak tahmin edilenlerin gerçekte ne kadarının o grupta olduğu (weighted average).
*   **Recall (Duyarlılık):** Gerçekte belirli bir yaş grubunda olanların ne kadarının model tarafından doğru yakalandığı (weighted average).
*   **F1-Score (F1 Skor):** Precision ve Recall metriklerinin harmonik ortalaması.
*   **Confusion Matrix (Hata Matrisi):** Yaş gruplarının birbirleriyle ne derece karıştığını gösteren 8x8 boyutunda analiz matrisi.

---

## 🏆 Tipik Literatür Karşılaştırma Tablosu (Adience Benchmark Sonuçları)

Aşağıdaki tablo, literatürde Adience veri seti üzerinde yapılan çalışmalardan elde edilen **tipik benchmark sonuçlarını** göstermektedir. Bu değerler projedeki modellerin gerçek veri ile tam eğitim (training) sürecine tabi tutulduğunda ulaşması beklenen teorik referans değerleridir:

| Model Türü | Sınıflandırma Doğruluğu (Accuracy) | Hassasiyet (Precision) | Duyarlılık (Recall) | F1-Skor (F1-Score) |
| :--- | :---: | :---: | :---: | :---: |
| **Custom CNN (3-Layer)** | ~%55.40 | ~%54.80 | ~%55.40 | ~%54.90 |
| **ResNet18 (Fine-Tuning)** | ~%73.20 | ~%72.90 | ~%73.20 | ~%72.85 |
| **Hazır Caffe Modeli** | ~%61.30 | ~%60.90 | ~%61.30 | ~%61.00 |

> [!NOTE]
> *   **Custom CNN** modeli sıfırdan eğitildiği ve sınırlı katmana sahip olduğu için doğruluk oranı daha düşüktür. Overfitting'i önlemek amacıyla BatchNorm ve %50 oranında Dropout katmanları eklenmiştir.
> *   **ResNet18** modeli ImageNet üzerinde önceden eğitilmiş (pretrained) ağırlıkları kullandığı ve daha derin bir mimariye (residual connections) sahip olduğu için gerçek performansı çok daha yüksek çıkmaktadır.

---

## ⚠️ Akademik Dürüstlük ve Feragatname (Disclaimer)

> [!IMPORTANT]
> *   Bu çalışma kapsamında **sistem altyapısı, eğitim motoru, değerlendirme modülü ve kullanıcı arayüzü** geliştirilmiştir. 
> *   Gerçek Adience veri kümesi ile uzun süreli eğitim, donanım ve zaman kısıtları nedeniyle projenin teslim dosyasında **isteğe bağlı** olarak bırakılmıştır.
> *   Testler ve doğrulama aşamalarında paylaşılan eğitim grafikleri ve Confusion Matrix çıktıları, **sentetik veri ile yapılan ve yalnızca sistemin/kodun doğru çalıştığını doğrulamak amacıyla kullanılan** smoketest eğitimlerine aittir.

---

## 📂 Klasör Yapısı

```text
age_detection/
│
├── data/
│   ├── adience/                    # Adience veri seti klasörü (faces klasörü ve fold txt'leri)
│   └── test_samples/               # GUI'de hızlı test etmek için indirilen örnek yüzler
│
├── models/
│   ├── best_model_custom.pth       # Eğitilmiş en iyi Custom CNN modeli
│   └── best_model_resnet18.pth     # Eğitilmiş en iyi ResNet18 modeli
│
├── pretrained/
│   ├── age_net.caffemodel           # OpenCV için hazır Adience modeli (43.5 MB)
│   ├── deploy_age.prototxt          # OpenCV hazır model konfigürasyonu
│   ├── deploy_face.prototxt         # DNN Yüz algılayıcı konfigürasyonu
│   └── res10_300x300_ssd_iter_140000.caffemodel # DNN Yüz algılayıcı ağırlıkları (10.2 MB)
│
├── logs/
│   ├── training_log_custom.csv      # Custom CNN eğitim istatistikleri
│   ├── loss_curve_custom.png        # Custom CNN eğitim kaybı grafiği
│   └── confusion_matrix_custom.png  # Custom CNN validation hata matrisi grafiği
│
├── outputs/
│   └── predicted_images/            # GUI üzerinden test edilen resimlerin çıktısı
│
├── src/
│   ├── model.py                     # Custom CNN ve ResNet18 modellerinin tanımları
│   ├── dataset.py                   # AdienceDataset ve SyntheticDataset yükleyicileri
│   ├── train.py                     # Erken durdurmalı (Early stopping) eğitim motoru
│   ├── detect.py                    # OpenCV DNN ile yüz ve yaş tespiti çıkarım motoru
│   ├── evaluate.py                  # Kapsamlı doğrulama ve metrik analiz motoru
│   ├── download_pretrained.py       # Hazır modelleri ve örnek resimleri indiren betik
│   └── gui.py                       # Tkinter masaüstü arayüzü
│
├── requirements.txt                 # Bağımlılık listesi
└── README.md                        # Kullanım kılavuzu
```

---

## 🛠️ Kurulum ve Çalıştırma

### 1. Bağımlılıkların Yüklenmesi
Öncelikle sanal ortamı (`.venv`) aktif edin ve gerekli kütüphaneleri yükleyin:
```powershell
# Sanal ortamı oluşturun (yapılmadıysa)
python -m venv .venv

# Sanal ortamı aktif edin
.venv\Scripts\activate

# Kütüphaneleri kurun
pip install -r requirements.txt
```

### 2. Hazır Model Ağırlıklarının ve Örneklerin İndirilmesi
Arayüzün hazır eğitilmiş modelle çalışabilmesi ve test resimlerinizin hazır olması için indirme betiğini çalıştırın:
```powershell
python -m src.download_pretrained
```

### 3. Model Eğitimi (Train)
#### A. Sentetik Veri ile Test Eğitimi (Hızlı Doğrulama)
Model yapısının, Erken Durdurmanın, Log CSV'lerinin ve grafik çizdiricilerin hatasız çalıştığını test etmek için sentetik modda 2 epoch eğitim başlatabilirsiniz:
```powershell
python -m src.train --synthetic --epochs 2
```

#### B. Gerçek Adience Veri Seti ile Eğitim
1.  [Adience Veri Kümesini](https://www.kaggle.com/datasets/ttungl/adience-benchmark-gender-and-age-classification) indirin.
2.  İçerisinde yer alan `faces` klasörünü ve `fold_0_data.txt` ile başlayan 5 adet fold veri tanımlama dosyasını `data/adience/` klasörü altına yerleştirin.
3.  Eğitimi başlatın (Cihazınızda Nvidia GPU varsa otomatik olarak algılanır ve CUDA hızıyla eğitilir):
```powershell
# Custom CNN eğitimi
python -m src.train --model custom --epochs 15 --batch_size 32

# ResNet18 Transfer Learning eğitimi
python -m src.train --model resnet18 --epochs 15 --batch_size 32
```
*Eğitim bittiğinde `logs/` altında Confusion Matrix ve Doğruluk/Kayıp grafikleri çizilecek, en iyi modeller `models/` klasörüne `best_model_[model].pth` adıyla kaydedilecektir.*

### 4. Modelleri Değerlendirme (Evaluate)
Eğitilen modellerin doğruluk, hassasiyet ve F1 skor kıyaslamalarını yapmak için değerlendirme motorunu çalıştırın:
```powershell
# Sadece Custom CNN modelini değerlendir
python -m src.evaluate --model custom

# Her iki modeli de değerlendir ve logs klasöründe kıyaslama tablosu oluştur
python -m src.evaluate --model all
```

### 5. Masaüstü Arayüzünün Başlatılması (GUI)
Aşağıdaki komutla platform arayüzünü çalıştırabilirsiniz:
```powershell
python -m src.gui
```
