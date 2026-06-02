import os
import random
import cv2
import torch
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image, ImageTk

from src.detect import FaceAgeDetector


class AgeDetectionGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Yaş Tespiti ve Yüz Analiz Platformu (Deep Learning)")
        self.root.geometry("1200x800")
        self.root.minsize(1000, 700)
        
        # 1. Stil ve Renk Düzeni (Modern Premium Dark Mode)
        self.bg_color = "#121214"
        self.card_color = "#1e1e24"
        self.accent_color = "#00e676"  # Yeşil accent
        self.accent_blue = "#2979ff"  # Mavi accent
        self.text_color = "#ffffff"
        self.text_muted = "#a0a0b0"
        
        self.root.configure(bg=self.bg_color)
        
        # Tema ve stil ayarları
        self.style = ttk.Style()
        self.style.theme_use('clam')
        self.style.configure('.', background=self.card_color, foreground=self.text_color)
        self.style.configure('TLabel', background=self.card_color, foreground=self.text_color, font=('Helvetica', 10))
        self.style.configure('TButton', background=self.accent_blue, foreground=self.text_color, font=('Helvetica', 10, 'bold'), borderwidth=0)
        self.style.map('TButton', background=[('active', '#1565c0'), ('disabled', '#424242')])
        self.style.configure('Accent.TButton', background=self.accent_color, foreground="#000000", font=('Helvetica', 10, 'bold'), borderwidth=0)
        self.style.map('Accent.TButton', background=[('active', '#00c853'), ('disabled', '#424242')])
        self.style.configure('TCombobox', fieldbackground=self.bg_color, background=self.card_color, foreground=self.text_color)

        # 2. Değişkenler
        self.detector = None
        self.current_image_path = None
        self.webcam_active = False
        self.cap = None
        self.active_model_type = "caffe"
        
        # GPU / Cihaz Durumunu Kontrol Et
        self.device_str = "GPU (CUDA)" if torch.cuda.is_available() else "CPU (Yavaş)"
        
        # 3. GUI Elemanlarını Oluştur
        self.build_ui()
        
        # 4. Dedektörü Başlat (Hazır Caffe Modeliyle Başlatır)
        self.change_model()

    def build_ui(self):
        # Üst Başlık Paneli (Gradient/Modern Banner Tasarımı)
        header_frame = tk.Frame(self.root, bg=self.card_color, height=80)
        header_frame.pack(side=tk.TOP, fill=tk.X, padx=10, pady=10)
        header_frame.pack_propagate(False)
        
        title_label = tk.Label(
            header_frame, 
            text="YAŞ TESPİTİ VE YÜZ ANALİZ PLATFORMU", 
            font=('Helvetica', 18, 'bold'), 
            bg=self.card_color, 
            fg=self.text_color
        )
        title_label.pack(side=tk.LEFT, padx=20, pady=15)
        
        device_label = tk.Label(
            header_frame, 
            text=f"Çalışma Cihazı: {self.device_str}", 
            font=('Helvetica', 10, 'bold'), 
            bg=self.bg_color, 
            fg=self.accent_color if "CUDA" in self.device_str else self.text_muted,
            padx=10, 
            pady=5
        )
        device_label.pack(side=tk.RIGHT, padx=20, pady=20)

        # Ana İçerik Alanı
        main_content = tk.Frame(self.root, bg=self.bg_color)
        main_content.pack(fill=tk.BOTH, expand=True, padx=10, pady=5)
        
        # Sol Panel (Kontroller ve Ayarlar)
        left_panel = tk.Frame(main_content, bg=self.card_color, width=320)
        left_panel.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        left_panel.pack_propagate(False)
        
        # Model Bölümü
        model_group = tk.LabelFrame(
            left_panel, 
            text=" 1. Model Seçimi ", 
            font=('Helvetica', 11, 'bold'), 
            bg=self.card_color, 
            fg=self.accent_blue, 
            padx=15, 
            pady=15
        )
        model_group.pack(fill=tk.X, padx=15, pady=15)
        
        tk.Label(model_group, text="Tahmin Modeli:", bg=self.card_color).pack(anchor=tk.W, pady=(0, 5))
        self.model_combo = ttk.Combobox(
            model_group, 
            values=["Hazır Caffe Modeli (Adience)", "Custom CNN (Kendi Modelimiz)", "ResNet18 (Kendi Modelimiz)"],
            state="readonly"
        )
        self.model_combo.current(0)
        self.model_combo.pack(fill=tk.X, pady=(0, 10))
        self.model_combo.bind("<<ComboboxSelected>>", lambda e: self.change_model())
        
        # İşlem Bölümü
        control_group = tk.LabelFrame(
            left_panel, 
            text=" 2. İşlemler ", 
            font=('Helvetica', 11, 'bold'), 
            bg=self.card_color, 
            fg=self.accent_blue, 
            padx=15, 
            pady=15
        )
        control_group.pack(fill=tk.X, padx=15, pady=10)
        
        self.btn_load = ttk.Button(
            control_group, 
            text="Resim Yükle ve Analiz Et", 
            style='TButton', 
            command=self.load_image
        )
        self.btn_load.pack(fill=tk.X, pady=8)
        
        self.btn_random = ttk.Button(
            control_group, 
            text="Rastgele Test Resmi Yükle", 
            style='TButton', 
            command=self.load_random_sample
        )
        self.btn_random.pack(fill=tk.X, pady=8)
        
        self.btn_webcam = ttk.Button(
            control_group, 
            text="Canlı Webcam Başlat", 
            style='Accent.TButton', 
            command=self.toggle_webcam
        )
        self.btn_webcam.pack(fill=tk.X, pady=8)
        
        # Sonuçlar ve Bilgi Bölümü
        info_group = tk.LabelFrame(
            left_panel, 
            text=" 3. Analiz Bilgileri ", 
            font=('Helvetica', 11, 'bold'), 
            bg=self.card_color, 
            fg=self.accent_blue, 
            padx=15, 
            pady=15
        )
        info_group.pack(fill=tk.BOTH, expand=True, padx=15, pady=15)
        
        self.status_lbl = tk.Label(
            info_group, 
            text="Sistem Hazır.\nLütfen resim yükleyin veya webcam başlatın.", 
            justify=tk.LEFT, 
            bg=self.card_color, 
            fg=self.text_muted,
            wraplength=250
        )
        self.status_lbl.pack(anchor=tk.W, fill=tk.X)

        # Sağ Panel (Resim/Görüntü Alanı)
        right_panel = tk.Frame(main_content, bg=self.card_color)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        self.canvas_width = 750
        self.canvas_height = 550
        self.canvas = tk.Canvas(
            right_panel, 
            bg="#151518", 
            width=self.canvas_width, 
            height=self.canvas_height, 
            highlightthickness=0
        )
        self.canvas.pack(fill=tk.BOTH, expand=True, padx=15, pady=15)
        
        # İlk açılışta Canvas üzerine logo/talimat yazdır
        self.canvas.create_text(
            375, 275, 
            text="[ Görsel veya Canlı Yayın Ekranı ]\n\nBaşlamak için sol taraftaki kontrolleri kullanın.", 
            fill=self.text_muted, 
            font=('Helvetica', 12, 'bold'), 
            justify=tk.CENTER,
            tags="welcome_text"
        )
        
        # Alt Bilgi Çubuğu
        footer_frame = tk.Frame(self.root, bg=self.bg_color, height=30)
        footer_frame.pack(side=tk.BOTTOM, fill=tk.X, padx=10)
        
        footer_label = tk.Label(
            footer_frame, 
            text="Yaş Tespiti Akademik Dönem Projesi - PyTorch & OpenCV DNN", 
            font=('Helvetica', 8), 
            bg=self.bg_color, 
            fg=self.text_muted
        )
        footer_label.pack(side=tk.LEFT, pady=5)

    def change_model(self):
        """
        Kullanıcının Combobox üzerinden seçtiği modeli yükler.
        """
        selection = self.model_combo.get()
        if "Caffe" in selection:
            self.active_model_type = "caffe"
            model_path = None
        elif "Custom" in selection:
            self.active_model_type = "custom"
            model_path = "models/best_model_custom.pth"
        else:
            self.active_model_type = "resnet18"
            model_path = "models/best_model_resnet18.pth"
            
        self.update_status(f"Model yükleniyor: {selection}...\nLütfen bekleyin.")
        self.root.update_idletasks()
        
        try:
            self.detector = FaceAgeDetector(model_type=self.active_model_type, model_path=model_path)
            self.update_status(f"Başarıyla Yüklendi:\n{selection}\n\nAnalize Hazır.")
            # Eğer halihazırda bir resim yüklenmişse, yeni modelle tekrar analiz et
            if self.current_image_path and not self.webcam_active:
                self.process_selected_image(self.current_image_path)
        except Exception as e:
            self.update_status(f"HATA: Model yüklenemedi.\n\n{str(e)}")
            messagebox.showerror("Model Yükleme Hatası", f"Model dosyası bulunamadı veya yüklenemedi.\nLütfen önce eğitim yapın.\n\nHata: {e}")

    def update_status(self, text):
        self.status_lbl.configure(text=text, fg=self.text_color if "HATA" not in text else "#ff1744")

    def load_image(self):
        # Webcam aktifse kapat
        if self.webcam_active:
            self.toggle_webcam()
            
        file_path = filedialog.askopenfilename(
            title="Analiz Edilecek Resmi Seçin",
            filetypes=[("Resim Dosyaları", "*.jpg *.jpeg *.png *.bmp")]
        )
        if file_path:
            self.current_image_path = file_path
            self.process_selected_image(file_path)

    def load_random_sample(self):
        # Webcam aktifse kapat
        if self.webcam_active:
            self.toggle_webcam()
            
        sample_dir = os.path.join("data", "test_samples")
        if not os.path.exists(sample_dir):
            messagebox.showwarning(
                "Örnek Bulunamadı", 
                "Lütfen önce 'python src/download_pretrained.py' betiğini çalıştırarak test görsellerini indirin."
            )
            return
            
        samples = [os.path.join(sample_dir, f) for f in os.listdir(sample_dir) if f.endswith(('.png', '.jpg', '.jpeg'))]
        if not samples:
            messagebox.showwarning("Örnek Yok", "data/test_samples klasöründe görsel bulunamadı.")
            return
            
        selected_sample = random.choice(samples)
        self.current_image_path = selected_sample
        self.process_selected_image(selected_sample)

    def process_selected_image(self, path):
        if not self.detector:
            return
            
        self.update_status(f"Resim analiz ediliyor:\n{os.path.basename(path)}")
        
        try:
            # Resmi yükle ve analiz et
            frame = cv2.imread(path)
            if frame is None:
                raise FileNotFoundError("Resim okunamadı.")
                
            processed_frame, count = self.detector.process_image(frame)
            
            # Sonuçları ekrana yerleştir
            self.display_image(processed_frame)
            
            # Durum etiketini güncelle
            model_name = self.model_combo.get()
            if count == 0:
                self.update_status(
                    f"⚠️ Yüz Bulunamadı!\n\n"
                    f"Model: {model_name}\n\n"
                    f"Lütfen:\n"
                    f"• Daha net bir fotoğraf deneyin\n"
                    f"• Yüzün tam cepheden göründüğünden emin olun\n"
                    f"• Işık koşullarını iyileştirin"
                )
            else:
                self.update_status(
                    f"Analiz Tamamlandı! ✅\n\n"
                    f"Model: {model_name}\n"
                    f"Algılanan Yüz: {count}\n\n"
                    f"Çıktı 'outputs/predicted_images/' dizinine kaydedildi."
                )
            
            # Çıktıyı diske kaydet
            output_name = f"predicted_{os.path.basename(path)}"
            output_path = os.path.join("outputs", "predicted_images", output_name)
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            cv2.imwrite(output_path, processed_frame)
            
        except Exception as e:
            self.update_status(f"Analiz sırasında HATA oluştu:\n{e}")

    def display_image(self, bgr_img):
        # Canvas genişlik-yükseklik sınırlarını al
        canvas_w = self.canvas.winfo_width()
        canvas_h = self.canvas.winfo_height()
        if canvas_w < 100: canvas_w = self.canvas_width
        if canvas_h < 100: canvas_h = self.canvas_height
        
        # BGR -> RGB dönüşümü
        rgb_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb_img)
        
        # En boy oranını koruyarak yeniden boyutlandır
        img_w, img_h = pil_img.size
        ratio = min(canvas_w / img_w, canvas_h / img_h)
        new_w = int(img_w * ratio)
        new_h = int(img_h * ratio)
        
        resized_img = pil_img.resize((new_w, new_h), Image.Resampling.LANCZOS)
        self.tk_photo = ImageTk.PhotoImage(image=resized_img)
        
        # Canvas'ı temizle ve resmi merkezle
        self.canvas.delete("all")
        x_offset = (canvas_w - new_w) // 2
        y_offset = (canvas_h - new_h) // 2
        self.canvas.create_image(x_offset, y_offset, image=self.tk_photo, anchor=tk.NW)

    def toggle_webcam(self):
        if self.webcam_active:
            # Webcam'i Kapat
            self.webcam_active = False
            if self.cap:
                self.cap.release()
                self.cap = None
            self.btn_webcam.configure(text="Canlı Webcam Başlat", style='Accent.TButton')
            self.canvas.delete("all")
            self.canvas.create_text(
                375, 275, 
                text="[ Görsel veya Canlı Yayın Ekranı ]\n\nWebcam kapatıldı.", 
                fill=self.text_muted, 
                font=('Helvetica', 12, 'bold'), 
                justify=tk.CENTER
            )
            self.update_status("Webcam kapatıldı.\nSistem hazır.")
        else:
            # Webcam'i Aç
            self.update_status("Kamera başlatılıyor...")
            self.root.update_idletasks()
            
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                messagebox.showerror("Kamera Hatası", "Kamera açılamadı! Lütfen kameranın bağlı ve başka uygulama tarafından kullanılmadığından emin olun.")
                self.cap = None
                self.update_status("HATA: Kamera açılamadı.")
                return
                
            self.webcam_active = True
            self.btn_webcam.configure(text="Webcam Durdur", style='TButton')
            self.update_status("Webcam Canlı Analiz Aktif.\nModel her kareyi işliyor...")
            self.update_webcam_frame()

    def update_webcam_frame(self):
        if not self.webcam_active or not self.cap:
            return
            
        ret, frame = self.cap.read()
        if ret:
            # Frame üzerinde yüz ve yaş analizi yap
            processed_frame, count = self.detector.process_image(frame)
            
            # Görüntüle
            self.display_image(processed_frame)
            
        # 15 ms sonra tekrar çağır (~60 FPS teorik limit, donanıma göre değişir)
        self.root.after(15, self.update_webcam_frame)

    def on_closing(self):
        # Kapatılırken kamerayı serbest bırak
        if self.webcam_active and self.cap:
            self.cap.release()
        self.root.destroy()


def main():
    root = tk.Tk()
    app = AgeDetectionGUI(root)
    root.protocol("WM_DELETE_WINDOW", app.on_closing)
    root.mainloop()


if __name__ == "__main__":
    main()
