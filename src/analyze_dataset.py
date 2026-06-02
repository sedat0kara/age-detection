import os
import pandas as pd
from collections import Counter
from src.dataset import map_age_to_class, AGE_CLASSES

def analyze_split(fold_files, name):
    adience_dir = "data/adience"
    records = []
    
    for fold_file in fold_files:
        file_path = os.path.join(adience_dir, fold_file)
        if not os.path.exists(file_path):
            print(f"Hata: {file_path} bulunamadı.")
            continue
            
        df = pd.read_csv(file_path, sep='\t')
        for _, row in df.iterrows():
            age_label = row.get('age')
            class_idx = map_age_to_class(age_label)
            if class_idx is None:
                continue
                
            user_id = str(row.get('user_id'))
            original_image = str(row.get('original_image'))
            face_id = str(row.get('face_id'))
            
            img_name = f"coarse_tilt_aligned_face.{face_id}.{original_image}"
            img_path = os.path.join(adience_dir, "faces", user_id, img_name)
            
            # Disk üzerindeki varlığını doğrula
            if os.path.exists(img_path):
                records.append(class_idx)
                
    total = len(records)
    print(f"\n=== {name} Seti Analizi (Toplam: {total} Görsel) ===")
    
    counts = Counter(records)
    distribution = []
    for class_idx in sorted(AGE_CLASSES.keys()):
        count = counts.get(class_idx, 0)
        pct = (count / total) * 100 if total > 0 else 0
        age_range = AGE_CLASSES[class_idx]
        print(f"Sınıf {class_idx} ({age_range}): {count} görsel ({pct:.2f}%)")
        distribution.append((class_idx, age_range, count, pct))
        
    return counts, total

def main():
    train_folds = ["fold_0_data.txt", "fold_1_data.txt", "fold_2_data.txt", "fold_3_data.txt"]
    val_folds = ["fold_4_data.txt"]
    
    # 1. Analiz et
    train_counts, train_total = analyze_split(train_folds, "EĞİTİM (Train - Folds 0-3)")
    val_counts, val_total = analyze_split(val_folds, "DOĞRULAMA (Val - Fold 4)")
    
    # 2. Class Weights Hesapla (Inverse Frequency)
    # Ağırlık formülü: weight_c = Toplam_Örnek / (Sınıf_Sayısı * Sınıf_c_Örnek_Sayısı)
    print("\n=== Hesaplanan Sınıf Ağırlıkları (Class Weights - Inverse Frequency) ===")
    num_classes = len(AGE_CLASSES)
    weights = {}
    for class_idx in sorted(AGE_CLASSES.keys()):
        count = train_counts.get(class_idx, 0)
        if count > 0:
            weight = train_total / (num_classes * count)
        else:
            weight = 1.0
        weights[class_idx] = weight
        print(f"Sınıf {class_idx} ({AGE_CLASSES[class_idx]}): {weight:.4f}")
        
if __name__ == "__main__":
    main()
