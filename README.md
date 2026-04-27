# ImageWoof Classification with EfficientNet-B0 (Transfer Learning)

Fine-tuning a pretrained **EfficientNet-B0** model on the [ImageWoof](https://github.com/fastai/imagenette#imagewoof) dataset — a 10-class subset of ImageNet containing dog breeds. The project demonstrates a complete transfer learning workflow: loading pretrained weights, freezing the feature extractor, replacing the classifier head, and training end-to-end in a Jupyter Notebook.

---

## Dataset

**ImageWoof** contains images from 10 dog breed classes drawn from ImageNet:

| Label | Breed |
|---|---|
| n02086240 | Shih-Tzu |
| n02087394 | Rhodesian Ridgeback |
| n02088364 | Beagle |
| n02089973 | English Foxhound |
| n02093754 | Border Terrier |
| n02096294 | Australian Terrier |
| n02099601 | Golden Retriever |
| n02105641 | Old English Sheepdog |
| n02111889 | Samoyed |
| n02115641 | Dingo |

The `imagewoof200` variant used here resizes images to a maximum of 200px on the shorter side.

---

## Model Architecture

**Base model:** `EfficientNet-B0` (pretrained on ImageNet via `torchvision`)

**Strategy:** Feature Extraction (frozen backbone + custom head)

```
EfficientNet-B0
├── features (frozen — pretrained weights, requires_grad=False)
├── avgpool
└── classifier (replaced)
    ├── Dropout(p=0.2)
    └── Linear(in_features=1280, out_features=10)
```

Only the classifier head is trained. The backbone (`model.features`) is frozen to preserve the rich ImageNet representations.

---

## Workflow

```
1. Unzip dataset         →  imagewoof200/train & test
2. Load pretrained weights  →  EfficientNet_B0_Weights.DEFAULT
3. Use model's auto_transforms  →  Resize, Normalize (ImageNet stats)
4. Create DataLoaders    →  batch_size=32, shuffle=True
5. Freeze backbone       →  model.features.requires_grad = False
6. Replace classifier    →  Dropout + Linear(1280 → 10)
7. Train (5 epochs)      →  Adam, lr=0.001, CrossEntropyLoss
8. Evaluate              →  Per-epoch loss & accuracy
9. Predict on new image  →  transform_predict()
```

---

## Training Configuration

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Loss Function | CrossEntropyLoss |
| Epochs | 5 |
| Batch Size | 32 |
| Image Size | 224 × 224 |
| Workers | `os.cpu_count()` |
| Device | CUDA (if available) |

---

## Project Structure

```
ImageWoof/
├── ImageWoof.ipynb          # Main notebook (full workflow)
├── image_woof_data.zip      # Raw dataset (not tracked by git)
├── imagewoof200/            # Extracted dataset (not tracked by git)
│   ├── train/
│   └── test/
└── README.md
```

---

## Requirements

```
torch
torchvision
torchinfo
matplotlib
Pillow
```

Install with:

```bash
pip install torch torchvision torchinfo matplotlib Pillow
```

> For CUDA support, install the appropriate PyTorch build from [pytorch.org](https://pytorch.org/get-started/locally/).

---

## Quick Start

```bash
# 1. Clone / download the notebook
# 2. Place image_woof_data.zip in the project root
# 3. Run all cells in ImageWoof.ipynb
```

The notebook will:
- Unzip the dataset automatically
- Download pretrained EfficientNet-B0 weights
- Fine-tune for 5 epochs
- Run inference on a sample image

---

## Key Concepts Demonstrated

- **Transfer Learning** — reusing ImageNet-pretrained features for a related task
- **Feature Extraction** — freezing the backbone, training only the head
- **Auto-transforms** — using the model's own normalization pipeline (`weights.transforms()`)
- **torchinfo summary** — inspecting trainable vs. frozen parameters
- **Inference pipeline** — single-image prediction with softmax confidence score

---

---
---

# ImageWoof Sınıflandırması — EfficientNet-B0 (Transfer Learning) (Türkçe)

Önceden eğitilmiş **EfficientNet-B0** modelini, köpek ırklarından oluşan 10 sınıflı bir ImageNet alt kümesi olan [ImageWoof](https://github.com/fastai/imagenette#imagewoof) veri seti üzerinde ince ayar (fine-tuning) yaparak sınıflandırma. Proje; önceden eğitilmiş ağırlıkların yüklenmesi, özellik çıkarıcının dondurulması, sınıflandırıcı başlığının değiştirilmesi ve uçtan uca eğitim adımlarını kapsayan tam bir transfer learning iş akışını göstermektedir.

---

## Veri Seti

**ImageWoof**, ImageNet'ten alınan 10 köpek ırkı sınıfı içerir. Kullanılan `imagewoof200` varyantı, görüntüleri kısa kenar maksimum 200px olacak şekilde yeniden boyutlandırır.

---

## Model Mimarisi

**Temel model:** `EfficientNet-B0` (torchvision üzerinden ImageNet ile önceden eğitilmiş)

**Strateji:** Özellik Çıkarma (dondurulmuş gövde + özel başlık)

```
EfficientNet-B0
├── features (dondurulmuş — requires_grad=False)
├── avgpool
└── classifier (değiştirildi)
    ├── Dropout(p=0.2)
    └── Linear(in_features=1280, out_features=10)
```

Yalnızca sınıflandırıcı başlığı eğitilir. Gövde (`model.features`), ImageNet'ten öğrenilen zengin özellikleri korumak için dondurulmuştur.

---

## İş Akışı

```
1. Veri setini aç (unzip)     →  imagewoof200/train & test
2. Önceden eğitilmiş ağırlıkları yükle  →  EfficientNet_B0_Weights.DEFAULT
3. Modelin auto_transforms'unu kullan   →  Resize, Normalize (ImageNet istatistikleri)
4. DataLoader'ları oluştur    →  batch_size=32, shuffle=True
5. Gövdeyi dondur             →  model.features.requires_grad = False
6. Sınıflandırıcıyı değiştir →  Dropout + Linear(1280 → 10)
7. Eğit (5 epoch)             →  Adam, lr=0.001, CrossEntropyLoss
8. Değerlendir                →  Epoch başına loss & accuracy
9. Yeni görüntü tahmini       →  transform_predict()
```

---

## Eğitim Konfigürasyonu

| Parametre | Değer |
|---|---|
| Optimizer | Adam |
| Öğrenme Hızı | 0.001 |
| Kayıp Fonksiyonu | CrossEntropyLoss |
| Epoch Sayısı | 5 |
| Batch Size | 32 |
| Görüntü Boyutu | 224 × 224 |
| Workers | `os.cpu_count()` |
| Cihaz | CUDA (varsa) |

---

## Proje Yapısı

```
ImageWoof/
├── ImageWoof.ipynb          # Ana notebook (tam iş akışı)
├── image_woof_data.zip      # Ham veri seti (git ile takip edilmez)
├── imagewoof200/            # Çıkarılan veri seti (git ile takip edilmez)
│   ├── train/
│   └── test/
└── README.md
```

---

## Gereksinimler

```
torch
torchvision
torchinfo
matplotlib
Pillow
```

Yükleme:

```bash
pip install torch torchvision torchinfo matplotlib Pillow
```

---

## Hızlı Başlangıç

```bash
# 1. Notebook'u indir
# 2. image_woof_data.zip dosyasını proje köküne koy
# 3. ImageWoof.ipynb içindeki tüm hücreleri çalıştır
```

---

## Gösterilen Temel Kavramlar

- **Transfer Learning** — ImageNet'te öğrenilmiş özelliklerin ilgili bir görev için yeniden kullanılması
- **Feature Extraction** — Gövdeyi dondurarak yalnızca başlığı eğitmek
- **Auto-transforms** — Modelin kendi normalizasyon pipeline'ının kullanılması (`weights.transforms()`)
- **torchinfo summary** — Eğitilebilir ve dondurulmuş parametrelerin incelenmesi
- **Inference pipeline** — Softmax güven skoru ile tekli görüntü tahmini