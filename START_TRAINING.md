# 🚀 START TRAINING - Panduan Lengkap

## ✅ Persiapan Selesai!

Semua script sudah di-upgrade ke **50 epochs**:
- ✅ `train.py` - MobileNetV3 (50 epochs)
- ✅ `train_resnet.py` - ResNet50 (50 epochs)
- ✅ `finetune.py` - Fine-tuning v1 (50 epochs)
- ✅ `finetune_v2.py` - Fine-tuning v2 (50 epochs)

---

## 🎯 CARA MENJALANKAN TRAINING

### **Option 1: Training Otomatis Kedua Model** ⭐ (RECOMMENDED)

Jalankan di terminal:
```bash
python train_both_auto.py
```

**Ini akan:**
1. Backup model lama otomatis
2. Train MobileNetV3 (50 epochs)
3. Train ResNet50 (50 epochs)
4. Show summary lengkap

**Estimasi waktu:**
- GPU: 25-70 menit
- CPU: 2-4 jam

---

### **Option 2: Training Manual Satu per Satu**

#### **A. Train MobileNetV3 (Cepat)**
```bash
python train.py
```

**Output yang akan muncul:**
```
======================================================================
                    FRUIT CLASSIFICATION TRAINING
======================================================================

[Dataset] Loading dataset...
  Found 1200 images in training set
  Found 300 images in validation set

[Model] Building MobileNetV3 model...
  Total params: 2,257,984
  Trainable params: 2,223,872

[Training] Starting training with 50 epochs...

Epoch 1/50
████████████████████ 100% - loss: 0.5234 - accuracy: 0.7123 - val_loss: 0.4567 - val_accuracy: 0.7456
Epoch 2/50
████████████████████ 100% - loss: 0.4123 - accuracy: 0.7856 - val_loss: 0.3987 - val_accuracy: 0.7923
...
```

**Estimasi:**
- GPU: 10-30 menit
- CPU: 1-2 jam

---

#### **B. Train ResNet50 (Akurat)**
```bash
python train_resnet.py
```

**Output yang akan muncul:**
```
======================================================================
                FRUIT CLASSIFICATION - RESNET50 TRAINING
======================================================================

[Dataset] Loading dataset...
  Found 1200 images in training set
  Found 300 images in validation set

[Model] Building ResNet50 model...
  Total params: 23,587,712
  Trainable params: 23,534,592

[Training] Starting training with 50 epochs...

Epoch 1/50
████████████████████ 100% - loss: 0.4567 - accuracy: 0.7456 - val_loss: 0.3987 - val_accuracy: 0.7923
...
```

**Estimasi:**
- GPU: 15-40 menit
- CPU: 1.2-2.3 jam

---

### **Option 3: Interactive Menu**
```bash
python retrain_all_50epochs.py
```

**Menu:**
```
1. MobileNetV3 (train.py)
2. ResNet50 (train_resnet.py)
3. Fine-tuning v1 (finetune.py)
4. Fine-tuning v2 (finetune_v2.py)
5. Train SEMUA model
0. Keluar

Pilih opsi (0-5):
```

---

## 📊 MONITORING TRAINING

### **Cara 1: Lihat Terminal Output**
Training akan menampilkan progress real-time:
```
Epoch 10/50
30/30 ████████████████████ - 12s 400ms/step
loss: 0.3456 - accuracy: 0.8234 - val_loss: 0.2987 - val_accuracy: 0.8567
```

**Metrics yang ditampilkan:**
- **loss**: Training loss (harus turun)
- **accuracy**: Training accuracy (harus naik)
- **val_loss**: Validation loss (harus turun)
- **val_accuracy**: Validation accuracy (target: >75%)

---

### **Cara 2: Monitor File Changes**
Buka terminal baru dan jalankan:
```bash
python monitor_training.py
```

Output:
```
[10:30:15] Check #1
  - MobileNetV3: No change (8.5 MB)
  - ResNet50: No change (89.2 MB)

[10:30:45] Check #2
  ✓ MobileNetV3: UPDATED! (8.6 MB at 10:30:42)
  - ResNet50: No change (89.2 MB)
```

---

### **Cara 3: Manual Check**
```bash
# Windows PowerShell
dir fruit_*.keras | select Name, Length, LastWriteTime

# Windows CMD
dir fruit_*.keras

# Linux/Mac
ls -lh fruit_*.keras
```

---

## 📈 YANG AKAN TERJADI SAAT TRAINING

### **1. Backup Model Lama**
```
[Backup] Model lama → fruit_mobilenetv3_backup_20260106_003701.keras
[Backup] Model lama → fruit_resnet50_backup_20260106_003701.keras
```

### **2. Loading Dataset**
```
[Dataset] Loading dataset...
  Found 1200 images in training set
  Found 300 images in validation set
  Classes: ['Busuk', 'Segar']
```

### **3. Building Model**
```
[Model] Building MobileNetV3 model...
  Input shape: (224, 224, 3)
  Total params: 2,257,984
  Trainable params: 2,223,872
  Non-trainable params: 34,112
```

### **4. Training Progress**
```
Epoch 1/50
████████████████████ 100% - 15s 500ms/step
loss: 0.5234 - accuracy: 0.7123 - val_loss: 0.4567 - val_accuracy: 0.7456

Epoch 2/50
████████████████████ 100% - 12s 400ms/step
loss: 0.4123 - accuracy: 0.7856 - val_loss: 0.3987 - val_accuracy: 0.7923
...
```

### **5. Callbacks**
```
Epoch 15: ReduceLROnPlateau reducing learning rate to 0.0001
Epoch 20: val_accuracy improved from 0.7923 to 0.8234, saving model
Epoch 35: EarlyStopping - no improvement for 10 epochs
```

### **6. Training Complete**
```
[Training] Completed in 15.3 minutes

[Evaluation] Testing on validation set...
  Loss: 0.2456
  Accuracy: 0.8567 (85.67%)

[Saved] Model saved to: fruit_mobilenetv3.keras
[Saved] Training history plot: training_history.png
[Saved] Confusion matrix: confusion_matrix.png
```

---

## 🎯 TARGET METRICS

### **MobileNetV3 (50 epochs):**
```
Training Accuracy: 75-80%
Validation Accuracy: 70-75%
Loss: < 0.3
Val Loss: < 0.4
```

### **ResNet50 (50 epochs):**
```
Training Accuracy: 80-85%
Validation Accuracy: 75-80%
Loss: < 0.25
Val Loss: < 0.35
```

---

## ⏱️ TIMELINE ESTIMASI (GPU)

```
00:00 - Start training MobileNetV3
00:02 - Epoch 5/50 (10%)
00:05 - Epoch 15/50 (30%)
00:10 - Epoch 25/50 (50%)
00:15 - Epoch 40/50 (80%)
00:20 - MobileNetV3 selesai ✓

00:20 - Start training ResNet50
00:25 - Epoch 10/50 (20%)
00:35 - Epoch 25/50 (50%)
00:45 - Epoch 40/50 (80%)
00:55 - ResNet50 selesai ✓

Total: ~55 menit
```

---

## 📁 FILES YANG AKAN DIBUAT

### **Models:**
- `fruit_mobilenetv3.keras` (8-10 MB)
- `fruit_resnet50.keras` (85-95 MB)

### **Backups:**
- `fruit_mobilenetv3_backup_YYYYMMDD_HHMMSS.keras`
- `fruit_resnet50_backup_YYYYMMDD_HHMMSS.keras`

### **Visualizations:**
- `training_history.png` - Training curves
- `confusion_matrix.png` - Confusion matrix

---

## ✅ SETELAH TRAINING SELESAI

### **1. Verify Models**
```bash
# Check if models exist
ls -lh fruit_*.keras
```

Expected output:
```
fruit_mobilenetv3.keras          8.5 MB
fruit_resnet50.keras            89.2 MB
```

### **2. Test Models**
```bash
# Test MobileNetV3
python check_image.py test_images/apel_segar.jpg

# Test ResNet50 (edit MODEL_PATH first)
python check_image.py test_images/apel_segar.jpg
```

### **3. Compare Results**
```bash
python test_all_features.py
```

---

## 🚀 MULAI TRAINING SEKARANG!

### **Pilih salah satu command:**

**1. Training Otomatis (Recommended):**
```bash
python train_both_auto.py
```

**2. Training MobileNetV3 saja:**
```bash
python train.py
```

**3. Training ResNet50 saja:**
```bash
python train_resnet.py
```

**4. Interactive Menu:**
```bash
python retrain_all_50epochs.py
```

---

## 💡 TIPS

1. **Pastikan dataset sudah ada** di folder `dataset/train` dan `dataset/test`
2. **Close aplikasi lain** untuk performa maksimal
3. **Jangan interrupt** saat training (biarkan sampai selesai)
4. **Monitor progress** dengan `monitor_training.py`
5. **Backup model lama** sudah otomatis

---

**Ready? Jalankan salah satu command di atas! 🚀**

