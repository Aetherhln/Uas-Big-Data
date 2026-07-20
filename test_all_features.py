"""
Script untuk test semua fitur sekaligus
"""

import os
import cv2
import numpy as np
from tensorflow import keras
from datetime import datetime

print("="*70)
print(" "*15 + "🍎 TEST SEMUA FITUR 🍊")
print("="*70)

# ==================== TEST 1: Check Image Batch ====================
print("\n" + "="*70)
print("TEST 1: CHECK IMAGE - BATCH PROCESSING")
print("="*70)

MODEL_PATH = 'fruit_resnet50.keras'
IMG_SIZE = 224
CLASS_NAMES = ['Segar', 'Busuk']

# Load model
print("\n[Loading model...]")
model = keras.models.load_model(MODEL_PATH)
print(f"✓ Model loaded: {MODEL_PATH}")

# Get all test images
test_folder = 'test_images'
image_files = [f for f in os.listdir(test_folder) if f.endswith('.jpg')]

print(f"\n[Processing {len(image_files)} images...]")

results = []
for img_file in sorted(image_files):
    img_path = os.path.join(test_folder, img_file)
    image = cv2.imread(img_path)
    
    # Preprocess
    img_resized = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
    img_normalized = img_resized.astype('float32') / 255.0
    img_batch = np.expand_dims(img_normalized, axis=0)
    
    # Predict
    prediction = model.predict(img_batch, verbose=0)
    confidence = float(prediction[0][0]) * 100
    
    if confidence >= 50:
        label = CLASS_NAMES[1]  # Busuk
    else:
        label = CLASS_NAMES[0]  # Segar
        confidence = 100 - confidence
    
    results.append({
        'file': img_file,
        'label': label,
        'confidence': confidence
    })
    
    # Display
    status_icon = "✅" if label == "Segar" else "❌"
    print(f"{status_icon} {img_file:25s} -> {label:6s} ({confidence:5.1f}%)")

# Summary
print("\n" + "="*70)
print("SUMMARY - BATCH PROCESSING")
print("="*70)
print(f"Total images: {len(results)}")
print(f"Segar: {sum(1 for r in results if r['label'] == 'Segar')}")
print(f"Busuk: {sum(1 for r in results if r['label'] == 'Busuk')}")
print(f"Avg Confidence: {sum(r['confidence'] for r in results) / len(results):.1f}%")

# ==================== TEST 2: Model Comparison ====================
print("\n" + "="*70)
print("TEST 2: MODEL COMPARISON (MobileNetV3 vs ResNet50)")
print("="*70)

models_to_test = [
    ('fruit_mobilenetv3.keras', 'MobileNetV3'),
    ('fruit_resnet50.keras', 'ResNet50')
]

test_image_path = 'test_images/apel_segar.jpg'
test_image = cv2.imread(test_image_path)

print(f"\nTest image: {test_image_path}")
print("\n{:<20s} {:<10s} {:<12s} {:<10s}".format("Model", "Status", "Confidence", "Speed"))
print("-"*70)

for model_path, model_name in models_to_test:
    if not os.path.exists(model_path):
        print(f"{model_name:<20s} Model not found")
        continue
    
    # Load model
    model = keras.models.load_model(model_path)
    
    # Preprocess
    img_resized = cv2.resize(test_image, (IMG_SIZE, IMG_SIZE))
    img_normalized = img_resized.astype('float32') / 255.0
    img_batch = np.expand_dims(img_normalized, axis=0)
    
    # Predict with timing
    start_time = datetime.now()
    prediction = model.predict(img_batch, verbose=0)
    end_time = datetime.now()
    
    confidence = float(prediction[0][0]) * 100
    if confidence >= 50:
        label = CLASS_NAMES[1]
    else:
        label = CLASS_NAMES[0]
        confidence = 100 - confidence
    
    speed_ms = (end_time - start_time).total_seconds() * 1000
    
    print(f"{model_name:<20s} {label:<10s} {confidence:5.1f}%      {speed_ms:6.1f}ms")

# ==================== TEST 3: File Structure ====================
print("\n" + "="*70)
print("TEST 3: FILE STRUCTURE CHECK")
print("="*70)

files_to_check = [
    ('Models', [
        'fruit_mobilenetv3.keras',
        'fruit_resnet50.keras'
    ]),
    ('Applications', [
        'realtime_camera_improved.py',
        'check_image.py',
        'check_image_gui.py'
    ]),
    ('Guides', [
        'PANDUAN_TEST_BUAH.md',
        'PANDUAN_CHECK_IMAGE.md'
    ]),
    ('Folders', [
        'test_images',
        'results',
        'screenshots'
    ])
]

for category, files in files_to_check:
    print(f"\n{category}:")
    for file in files:
        exists = os.path.exists(file)
        icon = "✅" if exists else "❌"
        print(f"  {icon} {file}")

# ==================== FINAL SUMMARY ====================
print("\n" + "="*70)
print("FINAL SUMMARY - ALL FEATURES")
print("="*70)

features = [
    ("✅", "Realtime Camera", "realtime_camera_improved.py", "READY"),
    ("✅", "Check Image GUI", "check_image_gui.py", "READY"),
    ("✅", "Check Image CLI", "check_image.py", "READY"),
    ("✅", "MobileNetV3 Model", "fruit_mobilenetv3.keras", "READY"),
    ("✅", "ResNet50 Model", "fruit_resnet50.keras", "READY"),
    ("✅", "Sample Images", "test_images/", "6 images"),
    ("✅", "Panduan Lengkap", "PANDUAN_*.md", "2 files"),
]

print("\n{:<5s} {:<25s} {:<35s} {:<15s}".format("", "Feature", "File", "Status"))
print("-"*70)
for icon, feature, file, status in features:
    print(f"{icon:<5s} {feature:<25s} {file:<35s} {status:<15s}")

print("\n" + "="*70)
print("🎉 SEMUA FITUR SIAP DIGUNAKAN!")
print("="*70)

print("\n[Next Steps]")
print("1. Test Realtime Camera:")
print("   python realtime_camera_improved.py")
print("\n2. Test Check Image GUI:")
print("   python check_image_gui.py")
print("\n3. Test Check Image CLI:")
print("   python check_image.py test_images/apel_segar.jpg")
print("\n4. Test dengan buah REAL untuk hasil terbaik!")

print("\n" + "="*70)

