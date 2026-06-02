import os
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import confusion_matrix

from src.model import AgeCNN, ResNet18AgeClassifier
from src.dataset import AdienceDataset, SyntheticDataset, get_data_transforms, AGE_CLASSES


class EarlyStopping:
    """
    Validation loss belirli bir epoch boyunca iyileşmezse eğitimi durduran mekanizma.
    """
    def __init__(self, patience=5, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = None
        self.early_stop = False

    def __call__(self, val_loss):
        if self.best_loss is None:
            self.best_loss = val_loss
        elif val_loss > self.best_loss - self.min_delta:
            self.counter += 1
            print(f"\n[EarlyStopping] Sayıcı: {self.counter} / {self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_loss = val_loss
            self.counter = 0


def plot_curves(epochs_range, train_losses, val_losses, train_accs, val_accs, prefix):
    """
    Eğitim ve doğrulama süreçlerine ait Kayıp (Loss) ve Doğruluk (Accuracy) eğrilerini çizer.
    """
    os.makedirs("logs", exist_ok=True)
    
    # Loss grafiği
    plt.figure(figsize=(8, 5))
    plt.plot(epochs_range, train_losses, 'b-', label='Eğitim Kaybı (Train Loss)')
    plt.plot(epochs_range, val_losses, 'r-', label='Doğrulama Kaybı (Val Loss)')
    plt.title(f'{prefix} - Eğitim ve Doğrulama Kaybı (Loss)')
    plt.xlabel('Epoch')
    plt.ylabel('Kayıp (Loss)')
    plt.legend()
    plt.grid(True)
    plt.savefig(f'logs/loss_curve_{prefix.lower()}.png')
    plt.close()

    # Accuracy grafiği
    plt.figure(figsize=(8, 5))
    plt.plot(epochs_range, train_accs, 'b-', label='Eğitim Doğruluğu (Train Acc)')
    plt.plot(epochs_range, val_accs, 'r-', label='Doğrulama Doğruluğu (Val Acc)')
    plt.title(f'{prefix} - Eğitim ve Doğrulama Doğruluğu (Accuracy)')
    plt.xlabel('Epoch')
    plt.ylabel('Doğruluk (Accuracy)')
    plt.legend()
    plt.grid(True)
    plt.savefig(f'logs/accuracy_curve_{prefix.lower()}.png')
    plt.close()
    print(f"Eğitim eğrileri 'logs/' altına kaydedildi.")


def plot_confusion_matrix(y_true, y_pred, classes, filename):
    """
    Validation seti üzerinde hata analizini göstermek amacıyla Confusion Matrix grafiği çizer.
    """
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(10, 8))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Hata Matrisi (Confusion Matrix)')
    plt.colorbar()
    
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, [classes[i] for i in range(len(classes))], rotation=45)
    plt.yticks(tick_marks, [classes[i] for i in range(len(classes))])
    
    # Hücre içi sayıları yazdır
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            # Hücrenin içindeki sayı
            plt.text(j, i, format(cm[i, j], 'd'),
                     horizontalalignment="center",
                     color="white" if cm[i, j] > thresh else "black")
            
    plt.tight_layout()
    plt.ylabel('Gerçek Sınıf')
    plt.xlabel('Tahmin Edilen Sınıf')
    
    os.makedirs("logs", exist_ok=True)
    plt.savefig(filename)
    plt.close()
    print(f"Hata matrisi '{filename}' olarak kaydedildi.")


def train_epoch(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    progress_bar = tqdm(dataloader, desc="Eğitim", leave=False)
    for images, labels in progress_bar:
        images, labels = images.to(device), labels.to(device)
        
        # Gradients sıfırlama
        optimizer.zero_grad()
        
        # İleri yayılım (Forward pass)
        outputs = model(images)
        loss = criterion(outputs, labels)
        
        # Geri yayılım (Backward pass)
        loss.backward()
        optimizer.step()
        
        # İstatistikler
        running_loss += loss.item() * images.size(0)
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
        progress_bar.set_postfix(loss=loss.item(), acc=(correct/total)*100)
        
    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def validate_epoch(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    all_preds = []
    all_trues = []
    
    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
            
            all_preds.extend(predicted.cpu().numpy())
            all_trues.extend(labels.cpu().numpy())
            
    epoch_loss = running_loss / total
    epoch_acc = correct / total
    return epoch_loss, epoch_acc, all_trues, all_preds


def main():
    parser = argparse.ArgumentParser(description="Yaş Tespiti Modeli Eğitim Betiği")
    parser.add_argument("--epochs", type=int, default=15, help="Eğitilecek epoch sayısı")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch boyutu")
    parser.add_argument("--lr", type=float, default=0.001, help="Öğrenme hızı (Learning rate)")
    parser.add_argument("--model", type=str, default="custom", choices=["custom", "resnet18"], help="Model mimarisi seçimi")
    parser.add_argument("--synthetic", action="store_true", help="Adience yerine yapay sentetik verilerle eğit")
    parser.add_argument("--data_dir", type=str, default="data/adience", help="Adience veri seti kök klasörü")
    parser.add_argument("--patience", type=int, default=5, help="Early stopping sabır katsayısı")
    args = parser.parse_args()
    
    # 1. Cihaz Seçimi (CUDA GPU vs CPU)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\n[CIHAZ] Eğitim çalıştırılacak cihaz: {device}")
    if device.type == "cuda":
        print(f"[CIHAZ] GPU Markası: {torch.cuda.get_device_name(0)}")

    # Klasörleri oluştur
    os.makedirs("models", exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    # 2. Veri Yükleyicileri Hazırla
    train_transform, val_transform = get_data_transforms()
    
    use_synthetic = args.synthetic
    # Adience klasörü yoksa veya boşsa otomatik sentetik moda geç
    if not use_synthetic:
        faces_dir = os.path.join(args.data_dir, "faces")
        if not os.path.exists(args.data_dir) or not os.path.exists(faces_dir):
            print(f"\n[UYARI] '{args.data_dir}' dizini veya '{faces_dir}' klasörü bulunamadı.")
            print("Eğitim döngüsünü ve model yapılandırmasını test etmek amacıyla otomatik olarak SENTETİK MOD aktif ediliyor.")
            use_synthetic = True

    if use_synthetic:
        print("\n--- SENTETİK VERİ SETİ İLE EĞİTİM MODU BAŞLATILIYOR ---")
        train_dataset = SyntheticDataset(size=400, transform=train_transform)
        val_dataset = SyntheticDataset(size=100, transform=val_transform)
    else:
        print(f"\n--- ADIENCE VERİ SETİ İLE EĞİTİM MODU BAŞLATILIYOR (Veri Dizin: {args.data_dir}) ---")
        # Folds: 0-3 Eğitim, 4 Doğrulama (Validation)
        train_folds = ["fold_0_data.txt", "fold_1_data.txt", "fold_2_data.txt", "fold_3_data.txt"]
        val_folds = ["fold_4_data.txt"]
        
        try:
            train_dataset = AdienceDataset(args.data_dir, train_folds, transform=train_transform)
            val_dataset = AdienceDataset(args.data_dir, val_folds, transform=val_transform)
        except Exception as e:
            print(f"\n[HATA] Veri seti yüklenirken hata oluştu: {e}")
            print("Bunun yerine sentetik veriyle devam etmek isterseniz lütfen '--synthetic' parametresini ekleyin.")
            return

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    # 3. Model Seçimi ve Tanımlanması
    if args.model == "resnet18":
        print("[MODEL] ResNet18 Transfer Learning modeli seçildi.")
        model = ResNet18AgeClassifier(num_classes=8, pretrained=True)
    else:
        print("[MODEL] Özelleştirilmiş 3 Evrişimli CNN mimarisi seçildi.")
        model = AgeCNN(num_classes=8)
        
    model = model.to(device)

    # 4. Kayıp Fonksiyonu ve Optimize Edici
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    early_stopping = EarlyStopping(patience=args.patience)

    # İstatistik takip listeleri
    train_losses, train_accs = [], []
    val_losses, val_accs = [], []
    
    best_val_loss = float('inf')
    
    # CSV Log yapısı için liste
    history = []

    print(f"\nEğitim Başlıyor... Toplam Epoch Sayısı: {args.epochs}\n" + "="*50)
    
    for epoch in range(1, args.epochs + 1):
        print(f"\nEpoch {epoch}/{args.epochs}")
        
        # Eğitim ve Doğrulama Adımları
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc, val_trues, val_preds = validate_epoch(model, val_loader, criterion, device)
        
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        val_losses.append(val_loss)
        val_accs.append(val_acc)
        
        print(f"Eğitim Kayıp: {train_loss:.4f} | Doğruluk: %{train_acc*100:.2f}")
        print(f"Doğrulama Kayıp: {val_loss:.4f} | Doğruluk: %{val_acc*100:.2f}")
        
        # Log verisi kaydetme
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "val_loss": val_loss,
            "val_accuracy": val_acc
        })
        
        # Checkpoint: En iyi modeli kaydet (Best Model)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_path = f"models/best_model_{args.model}.pth"
            torch.save(model.state_dict(), best_path)
            print(f"[CHECKPOINT] En iyi model doğrulama kaybı ile güncellendi: {val_loss:.4f}. Kaydedildi: {best_path}")
            
            # En iyi model durumunda confusion matrix için tahminleri sakla
            best_preds = val_preds
            best_trues = val_trues
            
        # Checkpoint: Son modeli kaydet (Last Model)
        last_path = f"models/last_model_{args.model}.pth"
        torch.save(model.state_dict(), last_path)
        
        # Early Stopping Kontrolü
        early_stopping(val_loss)
        if early_stopping.early_stop:
            print(f"\n[EĞİTİM BİTTİ] Early stopping tetiklendi! En iyi doğrulama kaybı: {best_val_loss:.4f}")
            break

    # 5. Eğitim Loglarını CSV Olarak Kaydet
    log_df = pd.DataFrame(history)
    csv_log_path = f"logs/training_log_{args.model}.csv"
    log_df.to_csv(csv_log_path, index=False)
    print(f"\nEğitim günlükleri kaydedildi: {csv_log_path}")

    # 6. Sonuç Eğrilerini Çiz
    epochs_range = range(1, len(train_losses) + 1)
    plot_curves(epochs_range, train_losses, val_losses, train_accs, val_accs, args.model.upper())

    # 7. En İyi Model ile Hata Matrisini Çiz
    if 'best_preds' in locals():
        plot_confusion_matrix(
            best_trues, 
            best_preds, 
            AGE_CLASSES, 
            f"logs/confusion_matrix_{args.model}.png"
        )


if __name__ == "__main__":
    main()
