"""
Script untuk training MobileNetV3 dan ResNet50 secara bergantian
Dengan 50 epochs masing-masing
"""

import os
import sys
from datetime import datetime
import shutil

print("="*70)
print(" "*10 + "🚀 TRAINING BOTH MODELS - 50 EPOCHS")
print("="*70)

print("\n[INFO] Training akan dilakukan secara bergantian:")
print("  1. MobileNetV3 (50 epochs) - Estimasi: 10-30 menit (GPU)")
print("  2. ResNet50 (50 epochs) - Estimasi: 15-40 menit (GPU)")
print("  Total estimasi: 25-70 menit (GPU) atau 2-4 jam (CPU)")

print("\n" + "="*70)

# Konfirmasi
confirm = input("\nLanjutkan training kedua model? (y/n): ").strip().lower()

if confirm != 'y':
    print("\n✓ Dibatalkan")
    sys.exit(0)

# ==================== BACKUP MODEL LAMA ====================
print("\n" + "="*70)
print("BACKUP MODEL LAMA")
print("="*70)

models_to_backup = [
    ('fruit_mobilenetv3.keras', 'MobileNetV3'),
    ('fruit_resnet50.keras', 'ResNet50')
]

for model_file, model_name in models_to_backup:
    if os.path.exists(model_file):
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        backup_name = f"{model_file.replace('.keras', '')}_backup_{timestamp}.keras"
        
        try:
            shutil.copy2(model_file, backup_name)
            print(f"✓ {model_name}: {model_file} → {backup_name}")
        except Exception as e:
            print(f"⚠️  {model_name}: Gagal backup - {e}")
    else:
        print(f"ℹ️  {model_name}: Model tidak ada (akan dibuat baru)")

# ==================== TRAINING 1: MobileNetV3 ====================
print("\n" + "="*70)
print("[1/2] TRAINING: MobileNetV3 - 50 Epochs")
print("="*70)

print("\n[Start] Training MobileNetV3...")
print("  - Epochs: 50")
print("  - Model: fruit_mobilenetv3.keras")
print("  - Target akurasi: ~70-75%")
print("  - Estimasi waktu: 10-30 menit (GPU) atau 1-2 jam (CPU)")
print("\n" + "-"*70)

start_time_1 = datetime.now()

# Run training
exit_code_1 = os.system('python train.py')

end_time_1 = datetime.now()
duration_1 = (end_time_1 - start_time_1).total_seconds() / 60

if exit_code_1 == 0:
    print("\n" + "="*70)
    print(f"✓ MobileNetV3 SELESAI! (Waktu: {duration_1:.1f} menit)")
    print("="*70)
else:
    print("\n" + "="*70)
    print(f"✗ MobileNetV3 GAGAL! (Exit code: {exit_code_1})")
    print("="*70)
    
    retry = input("\nLanjutkan ke ResNet50? (y/n): ").strip().lower()
    if retry != 'y':
        print("\n✓ Training dihentikan")
        sys.exit(1)

# ==================== TRAINING 2: ResNet50 ====================
print("\n" + "="*70)
print("[2/2] TRAINING: ResNet50 - 50 Epochs")
print("="*70)

print("\n[Start] Training ResNet50...")
print("  - Epochs: 50")
print("  - Model: fruit_resnet50.keras")
print("  - Target akurasi: ~75-80%")
print("  - Estimasi waktu: 15-40 menit (GPU) atau 1.2-2.3 jam (CPU)")
print("\n" + "-"*70)

start_time_2 = datetime.now()

# Run training
exit_code_2 = os.system('python train_resnet.py')

end_time_2 = datetime.now()
duration_2 = (end_time_2 - start_time_2).total_seconds() / 60

if exit_code_2 == 0:
    print("\n" + "="*70)
    print(f"✓ ResNet50 SELESAI! (Waktu: {duration_2:.1f} menit)")
    print("="*70)
else:
    print("\n" + "="*70)
    print(f"✗ ResNet50 GAGAL! (Exit code: {exit_code_2})")
    print("="*70)

# ==================== SUMMARY ====================
print("\n" + "="*70)
print("🎉 TRAINING SELESAI - SUMMARY")
print("="*70)

total_duration = duration_1 + duration_2

print(f"\n[1] MobileNetV3:")
print(f"    Status: {'✓ SELESAI' if exit_code_1 == 0 else '✗ GAGAL'}")
print(f"    Waktu: {duration_1:.1f} menit")
print(f"    Model: fruit_mobilenetv3.keras")

print(f"\n[2] ResNet50:")
print(f"    Status: {'✓ SELESAI' if exit_code_2 == 0 else '✗ GAGAL'}")
print(f"    Waktu: {duration_2:.1f} menit")
print(f"    Model: fruit_resnet50.keras")

print(f"\n[Total]")
print(f"    Waktu total: {total_duration:.1f} menit ({total_duration/60:.1f} jam)")
print(f"    Success: {sum([exit_code_1 == 0, exit_code_2 == 0])}/2")

# ==================== NEXT STEPS ====================
print("\n" + "="*70)
print("NEXT STEPS")
print("="*70)

print("\n1. Test model baru:")
print("   python check_image.py test_images/apel_segar.jpg")

print("\n2. Bandingkan kedua model:")
print("   python test_all_features.py")

print("\n3. Test dengan camera:")
print("   python realtime_camera_improved.py")

print("\n4. Test dengan buah REAL untuk hasil terbaik!")

print("\n5. Update aplikasi untuk menggunakan model terbaik:")
print("   - Edit MODEL_PATH di realtime_camera_improved.py")
print("   - Edit MODEL_PATH di check_image_gui.py")
print("   - Edit MODEL_PATH di check_image.py")

print("\n" + "="*70)
print("✓ DONE!")
print("="*70)

