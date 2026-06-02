import os
import time
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, accuracy_score, precision_recall_fscore_support, f1_score

from src.model import AgeCNN, ResNet18AgeClassifier
from src.dataset import AdienceDataset, SyntheticDataset, get_data_transforms, AGE_CLASSES
from src.train import plot_confusion_matrix


def evaluate_model(model_type, model_path, dataloader, device):
    """
    Modeli belirtilen veri yükleyici (dataloader) üzerinde test eder ve metrikleri hesaplar.
    Hem macro hem weighted metrikler, model boyutu ve inference süresi raporlanır.
    """
    if model_type == "resnet18":
        model = ResNet18AgeClassifier(num_classes=8, pretrained=False)
    else:
        model = AgeCNN(num_classes=8)
        
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model dosyası bulunamadı: {model_path}")
    
    # Model boyutu ve parametre sayısı
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    model_size_mb = os.path.getsize(model_path) / (1024 * 1024)
        
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()

    all_trues = []
    all_preds = []
    total_samples = 0

    print(f"\n[EVAL] Model değerlendiriliyor: {model_type.upper()}")
    
    # Inference zamanı ölçümü
    start_time = time.time()
    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            
            all_trues.extend(labels.numpy())
            all_preds.extend(predicted.cpu().numpy())
            total_samples += images.size(0)
    elapsed_ms = (time.time() - start_time) * 1000
    ms_per_image = elapsed_ms / max(total_samples, 1)

    y_true = np.array(all_trues)
    y_pred = np.array(all_preds)

    # Macro metrikler (sınıf dengesizliğine karşı dirençli)
    acc = accuracy_score(y_true, y_pred)
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average='macro', zero_division=0
    )
    # Weighted metrikler (referans için)
    prec_w, rec_w, f1_w, _ = precision_recall_fscore_support(
        y_true, y_pred, average='weighted', zero_division=0
    )
    
    # Detaylı Sınıflandırma Raporu (Classification Report)
    class_names = [AGE_CLASSES[i] for i in range(len(AGE_CLASSES))]
    report_str = classification_report(y_true, y_pred, target_names=class_names, zero_division=0)
    
    return (
        acc, 
        prec_macro, rec_macro, f1_macro,
        prec_w, rec_w, f1_w,
        report_str, y_true, y_pred,
        total_params, model_size_mb, ms_per_image
    )


def main():
    parser = argparse.ArgumentParser(description="Model Değerlendirme ve Kıyaslama Motoru")
    parser.add_argument("--model", type=str, default="custom", choices=["custom", "resnet18", "all"], help="Değerlendirilecek model")
    parser.add_argument("--synthetic", action="store_true", help="Sentetik verilerle değerlendir")
    parser.add_argument("--data_dir", type=str, default="data/adience", help="Adience veri seti dizini")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[EVAL] Cihaz: {device}")

    # 1. Veri Yükleyiciyi Hazırla
    _, val_transform = get_data_transforms()
    
    use_synthetic = args.synthetic
    if not use_synthetic:
        faces_dir = os.path.join(args.data_dir, "faces")
        if not os.path.exists(args.data_dir) or not os.path.exists(faces_dir):
            print(f"[UYARI] '{args.data_dir}' dizini bulunamadı. Otomatik SENTETİK MOD aktif ediliyor.")
            use_synthetic = True

    if use_synthetic:
        print("[EVAL] Sentetik doğrulama veri seti yükleniyor...")
        val_dataset = SyntheticDataset(size=100, transform=val_transform)
    else:
        print(f"[EVAL] Adience doğrulama veri seti yükleniyor: {args.data_dir}")
        val_dataset = AdienceDataset(args.data_dir, ["fold_4_data.txt"], transform=val_transform)

    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=0)

    # Değerlendirilecek modellerin listesi
    models_to_eval = [args.model] if args.model != "all" else ["custom", "resnet18"]
    
    results = []

    for m_type in models_to_eval:
        model_path = f"models/best_model_{m_type}.pth"
        
        if not os.path.exists(model_path):
            print(f"[EVAL] HATA: '{model_path}' bulunamadı, bu model atlanıyor. Lütfen önce eğitin.")
            continue
            
        try:
            result = evaluate_model(m_type, model_path, val_loader, device)
            acc = result[0]
            prec_macro, rec_macro, f1_macro = result[1], result[2], result[3]
            prec_w, rec_w, f1_w = result[4], result[5], result[6]
            report, y_true, y_pred = result[7], result[8], result[9]
            total_params, model_size_mb, ms_per_image = result[10], result[11], result[12]
            
            # Sonuçları ekrana yazdır
            print("\n" + "="*60)
            print(f" MODEL: {m_type.upper()} SONUÇLARI")
            print("="*60)
            print(f"Doğruluk (Accuracy)       : %{acc*100:.2f}")
            print(f"")
            print(f"--- MACRO (Dengesizliğe dirençli) ---")
            print(f"Macro Precision           : %{prec_macro*100:.2f}")
            print(f"Macro Recall              : %{rec_macro*100:.2f}")
            print(f"Macro F1                  : %{f1_macro*100:.2f}")
            print(f"")
            print(f"--- WEIGHTED (Referans) ---")
            print(f"Weighted Precision        : %{prec_w*100:.2f}")
            print(f"Weighted Recall           : %{rec_w*100:.2f}")
            print(f"Weighted F1               : %{f1_w*100:.2f}")
            print(f"")
            print(f"--- MODEL İSTATİSTİKLERİ ---")
            print(f"Toplam Parametre          : {total_params:,}")
            print(f"Model Boyutu              : {model_size_mb:.1f} MB")
            print(f"Ortalama Inference Süresi : {ms_per_image:.1f} ms/görsel")
            print("-"*60)
            print("Detaylı Sınıflandırma Raporu:")
            print(report)
            
            # Raporu logs dizinine txt olarak kaydet
            os.makedirs("logs", exist_ok=True)
            report_file = f"logs/evaluation_report_{m_type}.txt"
            with open(report_file, "w", encoding="utf-8") as f:
                f.write(f"MODEL: {m_type.upper()} DEĞERLENDİRME RAPORU\n")
                f.write("="*40 + "\n")
                f.write(f"Accuracy          : {acc:.4f}\n")
                f.write(f"Macro Precision   : {prec_macro:.4f}\n")
                f.write(f"Macro Recall      : {rec_macro:.4f}\n")
                f.write(f"Macro F1          : {f1_macro:.4f}\n")
                f.write(f"Weighted Precision: {prec_w:.4f}\n")
                f.write(f"Weighted Recall   : {rec_w:.4f}\n")
                f.write(f"Weighted F1       : {f1_w:.4f}\n")
                f.write(f"Toplam Parametre  : {total_params:,}\n")
                f.write(f"Model Boyutu      : {model_size_mb:.1f} MB\n")
                f.write(f"Inference Süresi  : {ms_per_image:.1f} ms/görsel\n\n")
                f.write(report)
            print(f"[KAYDEDİLDİ] Rapor '{report_file}' dosyasına yazıldı.")

            # Hata Matrisini (Confusion Matrix) Çiz
            plot_confusion_matrix(
                y_true, 
                y_pred, 
                AGE_CLASSES, 
                f"logs/confusion_matrix_{m_type}.png"
            )
            
            # Sonuçları listeye ekle
            results.append({
                "Model": m_type.upper(),
                "Params": f"{total_params:,}",
                "Size (MB)": f"{model_size_mb:.1f}",
                "Accuracy": f"%{acc*100:.2f}",
                "Macro F1": f"%{f1_macro*100:.2f}",
                "Macro Prec": f"%{prec_macro*100:.2f}",
                "Macro Rec": f"%{rec_macro*100:.2f}",
                "ms/img": f"{ms_per_image:.1f}"
            })
            
        except Exception as e:
            print(f"[EVAL] Modeli değerlendirirken hata oluştu ({m_type}): {e}")

    # Karşılaştırma tablosunu yazdır
    if results:
        df_results = pd.DataFrame(results)
        print("\n" + "="*60)
        print(" MODEL KARŞILAŞTIRMA TABLOSU")
        print("="*60)
        print(df_results.to_string(index=False))
        print("="*60 + "\n")
        
        # Karşılaştırma tablosunu kaydet
        df_results.to_csv("logs/model_comparison.csv", index=False)


if __name__ == "__main__":
    main()
