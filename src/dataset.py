import os
import re
import torch
import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms

# Standart Adience Yaş Sınıfları ve Etiket Karşılıkları
AGE_CLASSES = {
    0: "0-2",
    1: "4-6",
    2: "8-13",
    3: "15-20",
    4: "25-32",
    5: "38-43",
    6: "48-53",
    7: "60+"
}

def map_age_to_class(age_str):
    """
    Adience veri setindeki düzensiz yaş etiketlerini 8 sınıfa eşler.
    Girdi: Yaş etiketi (örn: '(0, 2)', '25-32', '35', '(48, 53)')
    Çıktı: Sınıf indeksi (0-7) ya da None (geçersiz ise)
    """
    if not isinstance(age_str, str):
        return None
    
    age_str = age_str.strip().replace(" ", "")
    
    # Doğrudan eşleşmeler
    mapping = {
        '(0,2)': 0, '0-2': 0, '(0-2)': 0,
        '(4,6)': 1, '4-6': 1, '(4-6)': 1,
        '(8,12)': 2, '8-12': 2, '(8-12)': 2, '(8,13)': 2, '8-13': 2, '(8,13)': 2,
        '(15,20)': 3, '15-20': 3, '(15-20)': 3,
        '(25,32)': 4, '25-32': 4, '(25-32)': 4,
        '(38,43)': 5, '38-43': 5, '(38-43)': 5,
        '(48,53)': 6, '48-53': 6, '(48-53)': 6,
        '(60,100)': 7, '60-100': 7, '(60-100)': 7, '60+': 7
    }
    
    if age_str in mapping:
        return mapping[age_str]
    
    # Sayısal değer kontrolü
    try:
        val = int(age_str)
        if val <= 2: return 0
        elif val <= 6: return 1
        elif val <= 13: return 2
        elif val <= 20: return 3
        elif val <= 32: return 4
        elif val <= 43: return 5
        elif val <= 53: return 6
        else: return 7
    except ValueError:
        # Regex ile aralık tespiti, örn: "(25, 32)" veya "38-43"
        nums = re.findall(r'\d+', age_str)
        if len(nums) == 2:
            try:
                mean_val = (int(nums[0]) + int(nums[1])) / 2
                if mean_val <= 2: return 0
                elif mean_val <= 6: return 1
                elif mean_val <= 13: return 2
                elif mean_val <= 20: return 3
                elif mean_val <= 32: return 4
                elif mean_val <= 43: return 5
                elif mean_val <= 53: return 6
                else: return 7
            except ValueError:
                pass
    return None


class AdienceDataset(Dataset):
    """
    Adience Veri Kümesi için Özel PyTorch Veri Yükleyici.
    Veri kümesi yapısı:
    data/adience/
    ├── faces/                      # Tüm kullanıcı resim klasörleri
    │   └── [user_id]/
    │       └── coarse_tilt_aligned_face.[face_id].[original_image]
    ├── fold_0_data.txt
    ├── fold_1_data.txt
    ...
    """
    def __init__(self, root_dir, fold_files, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        self.samples = []
        
        # Dosya yollarının doğruluğunu kontrol et
        if not os.path.exists(root_dir):
            raise FileNotFoundError(
                f"Adience kök dizini bulunamadı: {root_dir}. "
                "Lütfen veri setini indirin ve 'data/adience' altına yerleştirin."
            )
            
        # Fold dosyalarını oku ve veriyi listele
        for fold_file in fold_files:
            file_path = os.path.join(root_dir, fold_file)
            if not os.path.exists(file_path):
                print(f"Uyarı: {fold_file} dosyası bulunamadı, atlanıyor...")
                continue
                
            # Adience fold dosyaları tab-ayrımlı (tsv) formatındadır
            df = pd.read_csv(file_path, sep='\t')
            for _, row in df.iterrows():
                user_id = str(row.get('user_id'))
                original_image = str(row.get('original_image'))
                face_id = str(row.get('face_id'))
                age_label = row.get('age')
                
                # Yaşı sınıf indeksine dönüştür
                class_idx = map_age_to_class(age_label)
                if class_idx is None:
                    continue
                
                # Görsel dosya adını oluştur
                # Örnek: faces/user_id/coarse_tilt_aligned_face.face_id.original_image
                img_name = f"coarse_tilt_aligned_face.{face_id}.{original_image}"
                img_path = os.path.join(root_dir, "faces", user_id, img_name)
                
                # Görselin diskte var olduğunu doğrula
                if os.path.exists(img_path):
                    self.samples.append((img_path, class_idx))
                    
        print(f"Toplam {len(self.samples)} geçerli Adience görsel örneği yüklendi.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        try:
            # Görüntüyü RGB modunda yükle
            img = Image.open(img_path).convert('RGB')
        except Exception as e:
            # Hatalı görüntüleri pas geçmek için boş beyaz bir görsel üretelim
            img = Image.new('RGB', (128, 128), color='white')
            
        if self.transform:
            img = self.transform(img)
            
        return img, label


class SyntheticDataset(Dataset):
    """
    Model eğitim döngüsünü ve kodların doğruluğunu test etmek için
    bellek içinde (in-memory) yapay görseller üreten Test Veri Kümesi.
    """
    def __init__(self, size=200, transform=None):
        self.size = size
        self.transform = transform
        self.samples = []
        
        # Rastgele 128x128 boyutunda görüntüler ve rastgele 0-7 arası sınıflar
        for _ in range(size):
            # Yapay bir yüz görseli temsili (Gürültü ve basit geometrik desenler)
            img_np = np.random.randint(0, 256, (128, 128, 3), dtype=np.uint8)
            # Görseli PIL formatına getir
            img = Image.fromarray(img_np)
            label = np.random.randint(0, 8)
            self.samples.append((img, label))

    def __len__(self):
        return self.size

    def __getitem__(self, idx):
        img, label = self.samples[idx]
        if self.transform:
            img = self.transform(img)
        return img, label


def get_data_transforms(image_size=(128, 128)):
    """
    Eğitim (Augmentation ile) ve Doğrulama/Test (sadece normalizasyon) 
    için dönüşüm boru hattı (transforms pipeline) tanımlar.
    """
    train_transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.RandomResizedCrop(size=image_size, scale=(0.8, 1.0)),
        transforms.ToTensor(),
        # ImageNet standart ortalamaları
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    return train_transform, val_transform


if __name__ == "__main__":
    # Sentetik veri seti testi
    train_t, val_t = get_data_transforms()
    synthetic_ds = SyntheticDataset(size=10, transform=train_t)
    loader = DataLoader(synthetic_ds, batch_size=2, shuffle=True)
    
    for x, y in loader:
        print(f"Sentetik Batch - Girdi Şekli: {x.shape}, Etiketler: {y}")
        break
    print("dataset.py testleri başarıyla tamamlandı.")
