import os
import cv2
import numpy as np
import torch
import torchvision.transforms as transforms
from PIL import Image

from src.model import AgeCNN, ResNet18AgeClassifier
from src.dataset import AGE_CLASSES

# Caffe modeli için standart yaş aralığı listesi (OpenCV Caffe Model)
CAFFE_AGE_LIST = ['(0-2)', '(4-6)', '(8-12)', '(15-20)', '(25-32)', '(38-43)', '(48-53)', '(60-100)']

# PyTorch modelleri için veri ön işleme (Normalizasyon ve Boyutlandırma)
INFERENCE_TRANSFORMS = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])


class FaceAgeDetector:
    """
    OpenCV DNN veya Haar Cascade ile yüz tespiti yapan,
    ardından kendi PyTorch modellerimiz veya hazır Caffe modeli ile
    yaş tespiti yapan sınıftır.
    """
    def __init__(self, model_type="caffe", model_path=None):
        self.model_type = model_type  # 'custom', 'resnet18' veya 'caffe'
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # 1. Yüz Algılayıcı Modellerini Yükle (DNN Face Detector)
        proto_path = "pretrained/deploy_face.prototxt"
        caffe_face_model = "pretrained/res10_300x300_ssd_iter_140000.caffemodel"
        
        if os.path.exists(proto_path) and os.path.exists(caffe_face_model):
            print("[INFO] OpenCV DNN Yüz Algılayıcı yükleniyor...")
            self.face_net = cv2.dnn.readNetFromCaffe(proto_path, caffe_face_model)
            self.use_dnn_face = True
        else:
            print("[WARNING] OpenCV DNN Yüz Algılayıcı dosyaları bulunamadı! Haar Cascade yedek algılayıcıya geçiliyor...")
            self.face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
            self.use_dnn_face = False

        # 2. Yaş Tahmin Modellerini Yükle
        self.age_model = None
        
        if self.model_type == "caffe":
            age_proto = "pretrained/deploy_age.prototxt"
            age_caffe = "pretrained/age_net.caffemodel"
            if os.path.exists(age_proto) and os.path.exists(age_caffe):
                print("[INFO] Hazır Caffe Yaş Modeli yükleniyor...")
                self.age_net = cv2.dnn.readNetFromCaffe(age_proto, age_caffe)
            else:
                raise FileNotFoundError(
                    "Hazır Caffe yaş tespiti modelleri 'pretrained/' klasöründe bulunamadı. "
                    "Lütfen önce 'python src/download_pretrained.py' betiğini çalıştırın."
                )
        
        elif self.model_type in ["custom", "resnet18"]:
            if not model_path:
                model_path = f"models/best_model_{self.model_type}.pth"
                
            if not os.path.exists(model_path):
                # Eğer best_model yoksa last_model dene
                fallback_path = f"models/last_model_{self.model_type}.pth"
                if os.path.exists(fallback_path):
                    model_path = fallback_path
                else:
                    raise FileNotFoundError(
                        f"Eğitilmiş PyTorch modeli bulunamadı: {model_path}. "
                        f"Lütfen önce modeli eğitin (python src/train.py --model {self.model_type}) "
                        "veya '--model caffe' seçeneğiyle hazır modeli kullanın."
                    )
            
            print(f"[INFO] Eğitilmiş PyTorch modeli ({self.model_type.upper()}) yükleniyor: {model_path}")
            
            if self.model_type == "resnet18":
                self.age_model = ResNet18AgeClassifier(num_classes=8, pretrained=False)
            else:
                self.age_model = AgeCNN(num_classes=8)
                
            # Ağırlıkları yükle
            state_dict = torch.load(model_path, map_location=self.device)
            self.age_model.load_state_dict(state_dict)
            self.age_model.to(self.device)
            self.age_model.eval()

    def detect_faces(self, frame):
        """
        Görseldeki yüzlerin koordinatlarını tespit eder.
        Girdi: OpenCV BGR formatında görsel matrisi
        Çıktı: [(x1, y1, x2, y2)] koordinat listesi
        """
        h, w = frame.shape[:2]
        face_boxes = []
        
        if self.use_dnn_face:
            # DNN Yüz algılama için blob hazırla (300x300, ortalama renk çıkarma)
            blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), (104.0, 177.0, 123.0))
            self.face_net.setInput(blob)
            detections = self.face_net.forward()
            
            for i in range(0, detections.shape[2]):
                confidence = detections[0, 0, i, 2]
                if confidence > 0.5:  # Yüz eşik değeri
                    box = detections[0, 0, i, 3:7] * np.array([w, h, w, h])
                    (x1, y1, x2, y2) = box.astype("int")
                    
                    # Sınırların görsel içinde kaldığından emin olalım
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(w - 1, x2), min(h - 1, y2)
                    face_boxes.append((x1, y1, x2, y2))
        else:
            # Haar Cascade yüz algılama
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
            for (x, y, fw, fh) in faces:
                face_boxes.append((x, y, x + fw, y + fh))
                
        return face_boxes

    def predict_age(self, face_crop):
        """
        Kırpılmış yüz görselinin yaşını tahmin eder.
        Girdi: BGR formatında kırpılmış yüz matrisi
        Çıktı: (yaş_grubu_metni, güven_skoru_yüzdesi)
        """
        if self.model_type == "caffe":
            # Caffe yaş modeli ön işlemesi
            # Adience modeli 227x227 girdi alır ve dnn.blobFromImage ile normalize edilir
            blob = cv2.dnn.blobFromImage(
                face_crop, 1.0, (227, 227), 
                (78.4263377603, 87.7689143744, 114.895847746), 
                swapRB=False
            )
            self.age_net.setInput(blob)
            preds = self.age_net.forward()
            
            idx = preds[0].argmax()
            age_text = CAFFE_AGE_LIST[idx]
            confidence = preds[0][idx] * 100
            
            return age_text, confidence
            
        else:
            # PyTorch Modelleri için ön işleme (Custom CNN ve ResNet18)
            # OpenCV BGR -> PIL RGB dönüşümü
            face_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(face_rgb)
            
            # Tensor dönüşümü ve batch boyutu ekleme
            face_tensor = INFERENCE_TRANSFORMS(pil_img).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                outputs = self.age_model(face_tensor)
                probs = torch.softmax(outputs, dim=1)
                
                confidence, preds = torch.max(probs, 1)
                class_idx = preds.item()
                age_text = AGE_CLASSES[class_idx]
                conf_percent = confidence.item() * 100
                
            return age_text, conf_percent

    def process_image(self, image_path_or_array, save_path=None):
        """
        Görseli işler, yüzleri bulur, yaş tahminlerini yazar ve çizili görseli döner.
        """
        if isinstance(image_path_or_array, str):
            frame = cv2.imread(image_path_or_array)
            if frame is None:
                raise FileNotFoundError(f"Resim yüklenemedi: {image_path_or_array}")
        else:
            frame = image_path_or_array.copy()
            
        face_boxes = self.detect_faces(frame)
        
        for (x1, y1, x2, y2) in face_boxes:
            # Yüz bölgesini kırp
            face_crop = frame[y1:y2, x1:x2]
            if face_crop.shape[0] < 10 or face_crop.shape[1] < 10:
                continue
                
            try:
                # Yaş tahmini al
                age_text, confidence = self.predict_age(face_crop)
                
                # Yüz etrafına kare kutu çiz (Yeşil renk)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                # Metin etiketini hazırlama
                label_text = f"Age: {age_text} ({confidence:.1f}%)"
                
                # Metnin arka planı için küçük bir kutu çizelim (Daha profesyonel görünüm)
                (text_width, text_height), baseline = cv2.getTextSize(
                    label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
                )
                cv2.rectangle(
                    frame, 
                    (x1, y1 - text_height - 8), 
                    (x1 + text_width, y1), 
                    (0, 255, 0), 
                    cv2.FILLED
                )
                
                # Yaş ve güven oranını yazdır
                cv2.putText(
                    frame, 
                    label_text, 
                    (x1, y1 - 4), 
                    cv2.FONT_HERSHEY_SIMPLEX, 
                    0.5, 
                    (0, 0, 0), 
                    1, 
                    cv2.LINE_AA
                )
            except Exception as e:
                print(f"Yüz analizi sırasında hata: {e}")
                
        # Çıktıyı kaydetme
        if save_path:
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            cv2.imwrite(save_path, frame)
            print(f"Çıktı görseli kaydedildi: {save_path}")
            
        return frame, len(face_boxes)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Görsel Üzerinde Yaş Tespiti Çalıştırma")
    parser.add_argument("--image", type=str, required=True, help="Test edilecek görsel yolu")
    parser.add_argument("--model", type=str, default="caffe", choices=["caffe", "custom", "resnet18"], help="Model türü")
    args = parser.parse_args()
    
    detector = FaceAgeDetector(model_type=args.model)
    output_filename = f"predicted_{os.path.basename(args.image)}"
    save_output_path = os.path.join("outputs", "predicted_images", output_filename)
    
    _, count = detector.process_image(args.image, save_path=save_output_path)
    print(f"Algılanan yüz sayısı: {count}")
