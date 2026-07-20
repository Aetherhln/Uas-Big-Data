"""
Script untuk test check_image.py dengan sample images
"""

import os
import cv2
import numpy as np

# Create test_images folder
if not os.path.exists('test_images'):
    os.makedirs('test_images')
    print("✓ Folder 'test_images' dibuat")

# Create sample images (untuk demo)
print("\n[Membuat sample images untuk demo...]")

# Sample 1: Apel Segar (simulasi dengan warna hijau-merah cerah)
img1 = np.zeros((400, 400, 3), dtype=np.uint8)
cv2.circle(img1, (200, 200), 150, (50, 200, 100), -1)  # Hijau-merah cerah
cv2.putText(img1, "APEL SEGAR", (100, 380), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
cv2.imwrite('test_images/apel_segar.jpg', img1)
print("✓ test_images/apel_segar.jpg")

# Sample 2: Apel Busuk (simulasi dengan warna coklat gelap)
img2 = np.zeros((400, 400, 3), dtype=np.uint8)
cv2.circle(img2, (200, 200), 150, (30, 60, 80), -1)  # Coklat gelap
# Tambah bercak
cv2.circle(img2, (180, 180), 30, (20, 40, 50), -1)
cv2.circle(img2, (220, 210), 25, (15, 35, 45), -1)
cv2.putText(img2, "APEL BUSUK", (100, 380), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
cv2.imwrite('test_images/apel_busuk.jpg', img2)
print("✓ test_images/apel_busuk.jpg")

# Sample 3: Pisang Segar (kuning cerah)
img3 = np.zeros((400, 400, 3), dtype=np.uint8)
cv2.ellipse(img3, (200, 200), (180, 80), 45, 0, 360, (0, 220, 255), -1)  # Kuning cerah
cv2.putText(img3, "PISANG SEGAR", (80, 380), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
cv2.imwrite('test_images/pisang_segar.jpg', img3)
print("✓ test_images/pisang_segar.jpg")

# Sample 4: Pisang Busuk (coklat gelap)
img4 = np.zeros((400, 400, 3), dtype=np.uint8)
cv2.ellipse(img4, (200, 200), (180, 80), 45, 0, 360, (20, 50, 70), -1)  # Coklat gelap
# Tambah bercak hitam
cv2.circle(img4, (180, 200), 20, (10, 20, 30), -1)
cv2.circle(img4, (220, 190), 25, (5, 15, 25), -1)
cv2.putText(img4, "PISANG BUSUK", (80, 380), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
cv2.imwrite('test_images/pisang_busuk.jpg', img4)
print("✓ test_images/pisang_busuk.jpg")

# Sample 5: Jeruk Segar (orange cerah)
img5 = np.zeros((400, 400, 3), dtype=np.uint8)
cv2.circle(img5, (200, 200), 140, (0, 140, 255), -1)  # Orange cerah
cv2.putText(img5, "JERUK SEGAR", (90, 380), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
cv2.imwrite('test_images/jeruk_segar.jpg', img5)
print("✓ test_images/jeruk_segar.jpg")

# Sample 6: Jeruk Busuk (orange gelap dengan bercak)
img6 = np.zeros((400, 400, 3), dtype=np.uint8)
cv2.circle(img6, (200, 200), 140, (0, 80, 120), -1)  # Orange gelap
# Tambah bercak hijau (jamur)
cv2.circle(img6, (170, 180), 30, (40, 80, 20), -1)
cv2.circle(img6, (230, 210), 25, (35, 75, 15), -1)
cv2.putText(img6, "JERUK BUSUK", (90, 380), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
cv2.imwrite('test_images/jeruk_busuk.jpg', img6)
print("✓ test_images/jeruk_busuk.jpg")

print("\n" + "="*60)
print("✓ Sample images berhasil dibuat di folder 'test_images/'")
print("="*60)

print("\n[Cara Test]")
print("\n1. GUI Version (Recommended):")
print("   python check_image_gui.py")
print("   - Klik 'Upload Foto'")
print("   - Pilih salah satu file di folder 'test_images/'")
print("   - Klik 'Cek Buah'")

print("\n2. Command Line - Single Image:")
print("   python check_image.py test_images/apel_segar.jpg")

print("\n3. Command Line - Batch:")
print("   python check_image.py")
print("   - Pilih: 2")
print("   - Path: test_images/apel_segar.jpg, test_images/apel_busuk.jpg")

print("\n4. Command Line - Folder:")
print("   python check_image.py")
print("   - Pilih: 3")
print("   - Folder: test_images")

print("\n" + "="*60)
print("NOTE: Ini adalah sample images untuk DEMO saja.")
print("Untuk hasil terbaik, gunakan FOTO BUAH REAL!")
print("="*60)

