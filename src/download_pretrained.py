import os
import sys
import requests

# Model URL'leri ve indirileceği dosya yolları
FILES_TO_DOWNLOAD = {
    # OpenCV Hazır Yaş Sınıflandırma Modeli (Caffe)
    "pretrained/deploy_age.prototxt": "https://raw.githubusercontent.com/ritvik03/Age-Gender_Prediction/master/deploy_age.prototxt",
    "pretrained/age_net.caffemodel": "https://github.com/ritvik03/Age-Gender_Prediction/raw/master/age_net.caffemodel",
    
    # OpenCV DNN Yüz Algılayıcı Modeli (Caffe ResNet-10 SSD)
    "pretrained/deploy_face.prototxt": "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt",
    "pretrained/res10_300x300_ssd_iter_140000.caffemodel": "https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel",
    
    # Yerel GUI testleri için örnek yüz resimleri
    "data/test_samples/woman.jpg": "https://github.com/opencv/opencv/raw/master/samples/data/lena.jpg",
    "data/test_samples/man.jpg": "https://github.com/ritvik03/Age-Gender_Prediction/raw/master/img.jpg",
    "data/test_samples/crowd.jpg": "https://github.com/ritvik03/Age-Gender_Prediction/raw/master/group_prediction.jpg"
}

def download_file(url, dest_path):
    """
    Belirtilen URL'deki dosyayı indirir ve ilerleme durumunu gösterir.
    """
    print(f"\nİndiriliyor: {url}")
    print(f"Hedef Yol: {dest_path}")
    
    # Hedef klasörün varlığını kontrol et
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    
    try:
        response = requests.get(url, stream=True, timeout=30)
        response.raise_for_status()
        
        total_size = int(response.headers.get('content-length', 0))
        block_size = 1024 * 1024  # 1 MB chunk
        
        downloaded = 0
        with open(dest_path, 'wb') as f:
            for data in response.iter_content(block_size):
                f.write(data)
                downloaded += len(data)
                if total_size > 0:
                    percent = (downloaded / total_size) * 100
                    mb_downloaded = downloaded / (1024 * 1024)
                    mb_total = total_size / (1024 * 1024)
                    sys.stdout.write(f"\rİlerleme: %{percent:.1f} ({mb_downloaded:.1f} MB / {mb_total:.1f} MB)")
                    sys.stdout.flush()
                else:
                    mb_downloaded = downloaded / (1024 * 1024)
                    sys.stdout.write(f"\rİlerleme: {mb_downloaded:.1f} MB indirildi (Toplam boyut bilinmiyor)")
                    sys.stdout.flush()
        print("\nİndirme tamamlandı!")
        return True
    except Exception as e:
        print(f"\nHATA: İndirme sırasında bir sorun oluştu: {e}")
        if os.path.exists(dest_path):
            os.remove(dest_path)  # Eksik indirilen dosyayı temizle
        return False

def main():
    print("=== Yaş Tespiti Projesi - Hazır Model İndirme Betiği ===")
    
    # age_detection kök dizininde çalıştığımızdan emin olalım
    # Eğer src altındaysak bir üst klasöre geçelim
    current_dir = os.getcwd()
    if os.path.basename(current_dir) == "src":
        os.chdir("..")
        print(f"Çalışma dizini değiştirildi: {os.getcwd()}")
        
    all_success = True
    for relative_path, url in FILES_TO_DOWNLOAD.items():
        dest_path = os.path.abspath(relative_path)
        
        # Eğer dosya zaten varsa indirme
        if os.path.exists(dest_path) and os.path.getsize(dest_path) > 1000:
            print(f"\n[Mevcut] {relative_path} zaten sistemde var, indirme atlanıyor.")
            continue
            
        success = download_file(url, dest_path)
        if not success:
            all_success = False
            
    if all_success:
        print("\n[BAŞARILI] Tüm hazır model dosyaları sorunsuz bir şekilde indirildi!")
    else:
        print("\n[UYARI] Bazı dosyalar indirilemedi. Lütfen internet bağlantınızı kontrol edip tekrar deneyin.")

if __name__ == "__main__":
    main()
