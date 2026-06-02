import torch
import torch.nn as nn
import torchvision.models as models

class AgeCNN(nn.Module):
    """
    3 Evrişimli (Convolutional) katman + Global Average Pooling ile
    özelleştirilmiş verimli CNN mimarisi.
    
    v2 Değişikliği: Flatten(32768) yerine AdaptiveAvgPool2d(1) kullanılıyor.
    Bu sayede parametre sayısı ~16.9M'den ~0.2M'ye düşüyor.
    
    Girdi Boyutu: (3, 128, 128)  [veya herhangi bir boyut]
    Çıktı Sınıf Sayısı: 8 (Adience yaş grupları)
    """
    def __init__(self, num_classes=8):
        super(AgeCNN, self).__init__()
        
        # Evrişim Katmanı 1
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)  # 128 -> 64
        
        # Evrişim Katmanı 2
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)  # 64 -> 32
        
        # Evrişim Katmanı 3
        self.conv3 = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.relu3 = nn.ReLU()
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)  # 32 -> 16
        
        # Global Average Pooling: her kanalın uzamsal ortalamasını al
        # 128x16x16 -> 128x1x1 -> (flatten ile) 128
        # Parametre tasarrufu: 32768*512 = 16.7M -> 128*256 = 32K
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()
        
        self.fc1 = nn.Linear(128, 256)
        self.relu_fc = nn.ReLU()
        self.dropout = nn.Dropout(p=0.5)
        
        # Yaş Sınıflandırma Katmanı
        self.fc2 = nn.Linear(256, num_classes)
        
    def forward(self, x):
        x = self.pool1(self.relu1(self.bn1(self.conv1(x))))
        x = self.pool2(self.relu2(self.bn2(self.conv2(x))))
        x = self.pool3(self.relu3(self.bn3(self.conv3(x))))
        
        x = self.gap(x)          # (B, 128, 16, 16) -> (B, 128, 1, 1)
        x = self.flatten(x)      # (B, 128, 1, 1)  -> (B, 128)
        x = self.dropout(self.relu_fc(self.fc1(x)))
        x = self.fc2(x)
        return x


class ResNet18AgeClassifier(nn.Module):
    """
    Akademik karşılaştırma için ResNet18 Transfer Öğrenme modeli.
    Önceden eğitilmiş ResNet18'in son sınıflandırma katmanı 8 yaş sınıfına 
    göre değiştirilmiştir.
    Girdi Boyutu: (3, 128, 128) veya (3, 224, 224)
    Çıktı Sınıf Sayısı: 8
    """
    def __init__(self, num_classes=8, pretrained=True):
        super(ResNet18AgeClassifier, self).__init__()
        
        # ResNet-18 modelini yükle
        if pretrained:
            # Güncel torchvision sürümleri için
            try:
                weights = models.ResNet18_Weights.DEFAULT
                self.resnet = models.resnet18(weights=weights)
            except AttributeError:
                # Eski torchvision sürümleri için fallback
                self.resnet = models.resnet18(pretrained=True)
        else:
            self.resnet = models.resnet18(pretrained=False)
            
        # Son katmanın (FC) özellik boyutunu al
        num_ftrs = self.resnet.fc.in_features
        
        # Son katmanı 512 boyutlu gizli katman ve 8 sınıflı çıkış ile özelleştir
        self.resnet.fc = nn.Sequential(
            nn.Linear(num_ftrs, 512),
            nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(512, num_classes)
        )
        
    def forward(self, x):
        return self.resnet(x)


# Model boyutu testi
if __name__ == "__main__":
    # Test custom CNN
    model_custom = AgeCNN(num_classes=8)
    dummy_input = torch.randn(2, 3, 128, 128)
    output_custom = model_custom(dummy_input)
    print(f"Custom CNN test başarılı. Girdi: {dummy_input.shape}, Çıktı: {output_custom.shape}")
    
    # Test ResNet18
    model_resnet = ResNet18AgeClassifier(num_classes=8, pretrained=False)
    output_resnet = model_resnet(dummy_input)
    print(f"ResNet18 test başarılı. Girdi: {dummy_input.shape}, Çıktı: {output_resnet.shape}")
