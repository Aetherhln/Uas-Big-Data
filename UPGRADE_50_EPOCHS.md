# 🚀 Upgrade Training ke 50 Epochs

## 📊 Perubahan yang Dilakukan

Semua training script telah di-upgrade dari epoch rendah ke **50 epochs** untuk akurasi yang lebih baik.

### **Before vs After:**

| Script | Before | After | Improvement |
|--------|--------|-------|-------------|
| **train.py** (MobileNetV3) | 25 epochs | **50 epochs** | +100% |
| **train_resnet.py** (ResNet50) | 30 epochs | **50 epochs** | +67% |
| **finetune.py** (Fine-tuning v1) | 15 epochs | **50 epochs** | +233% |
| **finetune_v2.py** (Fine-tuning v2) | 30 epochs | **50 epochs** | +67% |

---

## ⏱️ Estimasi Waktu Training (50 Epochs)

### **1. train.py - MobileNetV3**
- **GPU**: 10-30 menit
- **CPU**: 60-120 menit (1-2 jam)

### **2. train_resnet.py - ResNet50**
- **GPU**: 15-40 menit
- **CPU**: 70-140 menit (1.2-2.3 jam)

### **3. finetune.py - Fine-tuning v1**
- **GPU**: 15-35 menit
- **CPU**: 60-120 menit (1-2 jam)

### **4. finetune_v2.py - Fine-tuning v2**
- **GPU**: 15-35 menit
- **CPU**: 60-120 menit (1-2 jam)

---

## 📈 Ekspektasi Peningkatan Akurasi

### **MobileNetV3:**
- **Before (25 epochs)**: ~65% akurasi
- **After (50 epochs)**: ~70-75% akurasi (estimasi +5-10%)

### **ResNet50:**
- **Before (30 epochs)**: ~72% akurasi
- **After (50 epochs)**: ~75-80% akurasi (estimasi +3-8%)

### **Fine-tuning v1:**
- **Before (15 epochs)**: ~67% akurasi
- **After (50 epochs)**: ~72-77% akurasi (estimasi +5-10%)

### **Fine-tuning v2:**
- **Before (30 epochs)**: ~68% akurasi
- **After (50 epochs)**: ~73-78% akurasi (estimasi +5-10%)

---

## 🚀 Cara Re-train dengan 50 Epochs

### **Option 1: Train MobileNetV3 (Recommended untuk mulai)**
```bash
python train.py
```
- Paling cepat
- Cocok untuk real-time camera
- Estimasi: 10-30 menit (GPU) atau 1-2 jam (CPU)

### **Option 2: Train ResNet50 (Untuk akurasi maksimal)**
```bash
python train_resnet.py
```
- Akurasi lebih tinggi
- Sedikit lebih lambat
- Estimasi: 15-40 menit (GPU) atau 1.2-2.3 jam (CPU)

### **Option 3: Fine-tuning v1 (Dari model existing)**
```bash
python finetune.py
```
- Menggunakan model `fruit_mobilenetv3.keras` yang sudah ada
- Unfreeze 50 layer terakhir
- Estimasi: 15-35 menit (GPU) atau 1-2 jam (CPU)

### **Option 4: Fine-tuning v2 (Lebih konservatif)**
```bash
python finetune_v2.py
```
- Menggunakan model `fruit_mobilenetv3_finetuned.keras` yang sudah ada
- Unfreeze 20 layer (lebih konservatif)
- Estimasi: 15-35 menit (GPU) atau 1-2 jam (CPU)

---

## 📝 Rekomendasi

### **Untuk Akurasi Terbaik:**
1. **Train ResNet50** dengan 50 epochs
   ```bash
   python train_resnet.py
   ```
2. Tunggu hingga selesai (~15-40 menit GPU)
3. Update aplikasi untuk menggunakan model baru
4. Test dengan buah real

### **Untuk Kecepatan & Akurasi Seimbang:**
1. **Train MobileNetV3** dengan 50 epochs
   ```bash
   python train.py
   ```
2. Tunggu hingga selesai (~10-30 menit GPU)
3. Cocok untuk real-time camera

### **Untuk Fine-tuning Model Existing:**
1. **Fine-tune v2** dengan 50 epochs
   ```bash
   python finetune_v2.py
   ```
2. Menggunakan model yang sudah ada sebagai base
3. Lebih cepat converge

---

## 🔄 Update Aplikasi Setelah Re-training

### **1. Realtime Camera:**
Edit `realtime_camera_improved.py` line 21:
```python
# Untuk MobileNetV3 (lebih cepat)
MODEL_PATH = 'fruit_mobilenetv3.keras'

# Atau untuk ResNet50 (lebih akurat)
MODEL_PATH = 'fruit_resnet50.keras'
```

### **2. Check Image GUI:**
Edit `check_image_gui.py` line 22:
```python
MODEL_PATH = 'fruit_resnet50.keras'  # atau 'fruit_mobilenetv3.keras'
```

### **3. Check Image CLI:**
Edit `check_image.py` line 19:
```python
MODEL_PATH = 'fruit_resnet50.keras'  # atau 'fruit_mobilenetv3.keras'
```

---

## 📊 Monitoring Training

### **Selama Training, Perhatikan:**

1. **Training Accuracy**: Harus naik secara konsisten
2. **Validation Accuracy**: Harus naik (tidak overfitting)
3. **Loss**: Harus turun secara konsisten
4. **Early Stopping**: Akan stop otomatis jika tidak ada improvement

### **Tanda Training Baik:**
- ✅ Val accuracy naik konsisten
- ✅ Gap antara train & val accuracy kecil (<10%)
- ✅ Loss turun smooth

### **Tanda Overfitting:**
- ❌ Train accuracy tinggi, val accuracy rendah
- ❌ Gap besar (>15%)
- ❌ Val loss naik sementara train loss turun

---

## 💾 Backup Model Lama

Sebelum re-train, backup model lama:

```bash
# Backup MobileNetV3
copy fruit_mobilenetv3.keras fruit_mobilenetv3_25epochs_backup.keras

# Backup ResNet50
copy fruit_resnet50.keras fruit_resnet50_30epochs_backup.keras
```

Atau di Linux/Mac:
```bash
cp fruit_mobilenetv3.keras fruit_mobilenetv3_25epochs_backup.keras
cp fruit_resnet50.keras fruit_resnet50_30epochs_backup.keras
```

---

## 🎯 Next Steps

### **Step 1: Pilih Model untuk Re-train**
- MobileNetV3 (cepat) atau ResNet50 (akurat)

### **Step 2: Jalankan Training**
```bash
python train.py          # MobileNetV3
# atau
python train_resnet.py   # ResNet50
```

### **Step 3: Tunggu Hingga Selesai**
- Monitor progress di terminal
- Lihat grafik training history setelah selesai

### **Step 4: Test Model Baru**
```bash
# Test dengan image
python check_image.py test_images/apel_segar.jpg

# Test dengan camera
python realtime_camera_improved.py
```

### **Step 5: Bandingkan Hasil**
- Compare akurasi before vs after
- Test dengan buah real
- Lihat confidence score

---

## 📈 Expected Results

Dengan 50 epochs, Anda bisa expect:

- ✅ **Akurasi lebih tinggi** (+5-10%)
- ✅ **Confidence score lebih tinggi** (70-90%)
- ✅ **Prediksi lebih stabil**
- ✅ **Generalisasi lebih baik** pada buah yang belum pernah dilihat

---

**Siap untuk re-train? Pilih salah satu command di atas dan jalankan! 🚀**

