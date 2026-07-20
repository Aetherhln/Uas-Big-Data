"""
Script Training untuk Klasifikasi Buah Segar dan Busuk
Menggunakan Transfer Learning MobileNetV3Large
Dataset: 6 kelas (freshapples, freshbanana, freshoranges, rottenapples, rottenbanana, rottenoranges)
Output: 2 kelas (Segar, Busuk)
"""

import os
import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications import MobileNetV3Large
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns

# ==================== GPU/CPU CONFIGURATION ====================
print("="*60)
print("SYSTEM CONFIGURATION")
print("="*60)

# Cek GPU availability
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        # Set memory growth untuk GPU (mencegah OOM)
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"✅ GPU DETECTED: {len(gpus)} GPU(s)")
        print(f"   GPU akan digunakan untuk training (5-10x lebih cepat)")
        for i, gpu in enumerate(gpus):
            print(f"   GPU {i}: {gpu.name}")
    except RuntimeError as e:
        print(f"⚠️  GPU configuration error: {e}")
else:
    print("⚠️  No GPU detected - using CPU")
    print("   Training akan lebih lambat (~30-60 menit)")
    # Optimasi untuk CPU
    tf.config.threading.set_intra_op_parallelism_threads(0)  # Auto
    tf.config.threading.set_inter_op_parallelism_threads(0)  # Auto

print(f"\nTensorFlow version: {tf.__version__}")
print("="*60)

# ==================== KONFIGURASI ====================
IMG_SIZE = 224

# Batch size - lebih besar untuk GPU, lebih kecil untuk CPU
if gpus:
    BATCH_SIZE = 64  # GPU dapat handle batch lebih besar
    # Enable mixed precision untuk GPU (lebih cepat)
    tf.keras.mixed_precision.set_global_policy('mixed_float16')
    print("\n✅ Mixed precision training enabled (faster on GPU)")
else:
    BATCH_SIZE = 32  # CPU menggunakan batch lebih kecil

EPOCHS = 50  # Upgraded untuk akurasi lebih baik
LEARNING_RATE = 1e-4

TRAIN_DIR = 'dataset/train'
TEST_DIR = 'dataset/test'
MODEL_PATH = 'fruit_mobilenetv3.keras'  # Format Keras 3.x native

print(f"\nTraining Configuration:")
print(f"  - Batch Size: {BATCH_SIZE}")
print(f"  - Epochs: {EPOCHS}")
print(f"  - Learning Rate: {LEARNING_RATE}")
print(f"  - Image Size: {IMG_SIZE}x{IMG_SIZE}")

# Mapping 6 kelas ke 2 kelas
# 0 = Segar (fresh*)
# 1 = Busuk (rotten*)
CLASS_MAPPING = {
    'freshapples': 0,
    'freshbanana': 0,
    'freshoranges': 0,
    'rottenapples': 1,
    'rottenbanana': 1,
    'rottenoranges': 1
}

CLASS_NAMES = ['Segar', 'Busuk']

print("="*60)
print("KLASIFIKASI BUAH SEGAR DAN BUSUK - MOBILENETV3")
print("="*60)

# ==================== DATA AUGMENTATION ====================
print("\n[1] Menyiapkan Data Augmentation...")

# Data augmentation untuk training
train_datagen = ImageDataGenerator(
    rescale=1./255,
    rotation_range=20,
    zoom_range=0.2,
    horizontal_flip=True,
    brightness_range=[0.8, 1.2],
    validation_split=0.2  # 20% untuk validasi
)

# Hanya rescaling untuk test
test_datagen = ImageDataGenerator(rescale=1./255)

# Load data dengan 6 kelas terlebih dahulu
train_generator_temp = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='training',
    shuffle=True
)

validation_generator_temp = train_datagen.flow_from_directory(
    TRAIN_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    subset='validation',
    shuffle=False
)

test_generator_temp = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=(IMG_SIZE, IMG_SIZE),
    batch_size=BATCH_SIZE,
    class_mode='categorical',
    shuffle=False
)

print(f"Kelas yang terdeteksi: {train_generator_temp.class_indices}")
print(f"Total training samples: {train_generator_temp.samples}")
print(f"Total validation samples: {validation_generator_temp.samples}")
print(f"Total test samples: {test_generator_temp.samples}")

# ==================== CUSTOM DATA GENERATOR ====================
print("\n[2] Membuat Custom Generator untuk Mapping 2 Kelas...")

class BinaryClassGenerator(keras.utils.Sequence):
    """Custom generator untuk mengkonversi 6 kelas menjadi 2 kelas"""
    
    def __init__(self, generator, class_mapping):
        self.generator = generator
        self.class_mapping = class_mapping
        # Buat mapping dari index ke binary class
        self.index_mapping = {}
        for class_name, binary_class in class_mapping.items():
            if class_name in generator.class_indices:
                original_index = generator.class_indices[class_name]
                self.index_mapping[original_index] = binary_class
    
    def __len__(self):
        return len(self.generator)
    
    def __getitem__(self, index):
        # Ambil batch dari generator asli
        batch_x, batch_y = self.generator[index]
        
        # Konversi label dari 6 kelas ke 2 kelas
        batch_y_binary = np.zeros((batch_y.shape[0], 2))
        for i in range(batch_y.shape[0]):
            # Cari index kelas asli (6 kelas)
            original_class = np.argmax(batch_y[i])
            # Map ke binary class (2 kelas)
            binary_class = self.index_mapping[original_class]
            batch_y_binary[i, binary_class] = 1
        
        return batch_x, batch_y_binary
    
    def on_epoch_end(self):
        self.generator.on_epoch_end()

# Buat binary class generators
train_generator = BinaryClassGenerator(train_generator_temp, CLASS_MAPPING)
validation_generator = BinaryClassGenerator(validation_generator_temp, CLASS_MAPPING)
test_generator = BinaryClassGenerator(test_generator_temp, CLASS_MAPPING)

print("✓ Custom generator berhasil dibuat")
print(f"Output classes: {CLASS_NAMES}")

# ==================== BUILD MODEL ====================
print("\n[3] Membangun Model MobileNetV3Large...")

# Load MobileNetV3Large pretrained dengan ImageNet
base_model = MobileNetV3Large(
    input_shape=(IMG_SIZE, IMG_SIZE, 3),
    include_top=False,
    weights='imagenet'
)

# Freeze base model pada tahap awal
base_model.trainable = False

# Tambahkan custom classifier
x = base_model.output
x = GlobalAveragePooling2D()(x)
x = Dense(128, activation='relu', name='dense_1')(x)
x = Dropout(0.5, name='dropout')(x)
predictions = Dense(2, activation='softmax', name='output')(x)

# Buat model final
model = Model(inputs=base_model.input, outputs=predictions)

# Compile model
model.compile(
    optimizer=Adam(learning_rate=LEARNING_RATE),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("✓ Model berhasil dibuat")
print(f"\nArsitektur Model:")
model.summary()

# ==================== CALLBACKS ====================
print("\n[4] Menyiapkan Callbacks...")

# ModelCheckpoint untuk menyimpan model terbaik
checkpoint = ModelCheckpoint(
    MODEL_PATH,
    monitor='val_accuracy',
    save_best_only=True,
    mode='max',
    verbose=1
)

# EarlyStopping untuk mencegah overfitting
early_stopping = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True,
    verbose=1
)

callbacks = [checkpoint, early_stopping]
print("✓ Callbacks berhasil disiapkan")

# ==================== TRAINING ====================
print("\n[5] Memulai Training...")
print(f"Epochs: {EPOCHS}")
print(f"Batch Size: {BATCH_SIZE}")
print(f"Learning Rate: {LEARNING_RATE}")
if gpus:
    print(f"Device: GPU ({gpus[0].name})")
    print("⚡ Training dengan GPU - Estimasi waktu: 10-30 menit (50 epochs)")
else:
    print(f"Device: CPU")
    print("⏳ Training dengan CPU - Estimasi waktu: 60-120 menit (50 epochs)")
print("-"*60)

history = model.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=validation_generator,
    callbacks=callbacks,
    verbose=1
)

print("\n✓ Training selesai!")

# ==================== PLOT TRAINING HISTORY ====================
print("\n[6] Membuat Plot Training History...")

plt.figure(figsize=(12, 4))

# Plot accuracy
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)

# Plot loss
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
print("✓ Plot disimpan sebagai 'training_history.png'")
plt.show()

# ==================== EVALUATION ====================
print("\n[7] Evaluasi Model pada Test Set...")

# Load model terbaik
model = keras.models.load_model(MODEL_PATH)
print(f"✓ Model terbaik dimuat dari '{MODEL_PATH}'")

# Prediksi pada test set
y_pred = []
y_true = []

for i in range(len(test_generator)):
    batch_x, batch_y = test_generator[i]
    predictions = model.predict(batch_x, verbose=0)
    y_pred.extend(np.argmax(predictions, axis=1))
    y_true.extend(np.argmax(batch_y, axis=1))

y_pred = np.array(y_pred)
y_true = np.array(y_true)

# Classification Report
print("\n" + "="*60)
print("CLASSIFICATION REPORT")
print("="*60)
print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))

# Confusion Matrix
print("\n" + "="*60)
print("CONFUSION MATRIX")
print("="*60)
cm = confusion_matrix(y_true, y_pred)
print(cm)

# Plot Confusion Matrix
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
plt.title('Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
print("\n✓ Confusion matrix disimpan sebagai 'confusion_matrix.png'")
plt.show()

# Hitung akurasi
accuracy = np.sum(y_pred == y_true) / len(y_true)
print(f"\n{'='*60}")
print(f"TEST ACCURACY: {accuracy*100:.2f}%")
print(f"{'='*60}")

print("\n✓ Training dan evaluasi selesai!")
print(f"✓ Model disimpan di: {MODEL_PATH}")
print("\nAnda dapat menggunakan model ini untuk prediksi real-time dengan:")
print("  python realtime_camera.py")

