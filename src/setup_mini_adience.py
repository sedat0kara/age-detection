import os
import sys
import requests
import pandas as pd

# 8 Yaş grubunu temsil eden Wikimedia Commons Special:FilePath ve GitHub görsel yolları
TEST_FACES = [
    {
        "url": "https://commons.wikimedia.org/wiki/Special:FilePath/Baby_portrait.jpg",
        "user_id": "user_baby",
        "original_image": "baby.jpg",
        "face_id": "0",
        "age": "0-2"
    },
    {
        "url": "https://commons.wikimedia.org/wiki/Special:FilePath/Young_girl.JPG",
        "user_id": "user_child1",
        "original_image": "child_4_6.jpg",
        "face_id": "1",
        "age": "4-6"
    },
    {
        "url": "https://commons.wikimedia.org/wiki/Special:FilePath/Albert_Einstein_as_a_child.jpg",
        "user_id": "user_child2",
        "original_image": "child_8_13.jpg",
        "face_id": "2",
        "age": "8-13"
    },
    {
        "url": "https://commons.wikimedia.org/wiki/Special:FilePath/AnneFrankSchoolPhoto.jpg",
        "user_id": "user_teen",
        "original_image": "teen_15_20.jpg",
        "face_id": "3",
        "age": "15-20"
    },
    {
        "url": "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/lena.jpg",
        "user_id": "user_lena",
        "original_image": "lena_25_32.jpg",
        "face_id": "4",
        "age": "25-32"
    },
    {
        "url": "https://commons.wikimedia.org/wiki/Special:FilePath/Michael_Jordan_in_2014.jpg",
        "user_id": "user_adult1",
        "original_image": "jordan_38_43.jpg",
        "face_id": "5",
        "age": "38-43"
    },
    {
        "url": "https://commons.wikimedia.org/wiki/Special:FilePath/President_Barack_Obama.jpg",
        "user_id": "user_obama",
        "original_image": "obama_48_53.jpg",
        "face_id": "6",
        "age": "48-53"
    },
    {
        "url": "https://commons.wikimedia.org/wiki/Special:FilePath/Albert_Einstein_1947.jpg",
        "user_id": "user_einstein",
        "original_image": "einstein_60.jpg",
        "face_id": "7",
        "age": "60+"
    }
]

def main():
    print("=== Mini Adience Veri Seti Kurulumu ===")
    
    # Kök dizinde olduğumuzdan emin olalım
    current_dir = os.getcwd()
    if os.path.basename(current_dir) == "src":
        os.chdir("..")
        
    adience_dir = os.path.join("data", "adience")
    faces_dir = os.path.join(adience_dir, "faces")
    os.makedirs(faces_dir, exist_ok=True)
    
    records = []
    
    # Wikimedia API kurallarına göre açıklayıcı bir User-Agent ekliyoruz
    headers = {
        'User-Agent': 'AgeDetectionUniversityProject/1.0 (sedat.student@example.edu) Python-Requests/2.31'
    }
    
    for item in TEST_FACES:
        user_id = item["user_id"]
        face_id = item["face_id"]
        orig_img = item["original_image"]
        age = item["age"]
        url = item["url"]
        
        target_name = f"coarse_tilt_aligned_face.{face_id}.{orig_img}"
        target_dir = os.path.join(faces_dir, user_id)
        os.makedirs(target_dir, exist_ok=True)
        target_path = os.path.join(target_dir, target_name)
        
        print(f"Yaş Grubu {age} için görsel indiriliyor: {url}")
        try:
            r = requests.get(url, headers=headers, timeout=25, allow_redirects=True)
            r.raise_for_status()
            with open(target_path, "wb") as f:
                f.write(r.content)
            print(f"Başarıyla kaydedildi: {target_path}")
            
            records.append({
                "user_id": user_id,
                "original_image": orig_img,
                "face_id": face_id,
                "age": age,
                "gender": "m" if "obama" in user_id or "einstein" in user_id or "jordan" in user_id else "f"
            })
        except Exception as e:
            print(f"UYARI: {url} indirilemedi! Hata: {e}")
            
    if not records:
        print("\nHATA: Hiçbir görsel indirilemedi. İnternet bağlantınızı kontrol edin.")
        return
        
    # fold_0_data.txt dosyasını oluştur (tab-ayrımlı formatta)
    df = pd.DataFrame(records)
    fold_path = os.path.join(adience_dir, "fold_0_data.txt")
    df.to_csv(fold_path, sep="\t", index=False)
    print(f"\n[BAŞARILI] {fold_path} metadata dosyası yazıldı!")
    print(f"Toplam {len(records)} adet gerçek Adience formatında görsel veri setine eklendi!")

if __name__ == "__main__":
    main()
