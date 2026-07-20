"""
Script untuk test GPU detection di TensorFlow
"""

import tensorflow as tf
import sys

print("="*70)
print("TENSORFLOW GPU DETECTION TEST")
print("="*70)

# Versi TensorFlow
print(f"\nTensorFlow Version: {tf.__version__}")

# Cek apakah GPU tersedia
print(f"\nGPU Available: {tf.config.list_physical_devices('GPU')}")

# List semua devices
print("\nAll Physical Devices:")
devices = tf.config.list_physical_devices()
for device in devices:
    print(f"  - {device}")

# Detail GPU
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print(f"\n✅ GPU DETECTED: {len(gpus)} GPU(s) found!")
    for i, gpu in enumerate(gpus):
        print(f"\nGPU {i}: {gpu}")
        try:
            # Get GPU details
            gpu_details = tf.config.experimental.get_device_details(gpu)
            print(f"  Details: {gpu_details}")
        except:
            print("  (Details not available)")
    
    # Test GPU computation
    print("\n" + "="*70)
    print("TESTING GPU COMPUTATION")
    print("="*70)
    
    try:
        with tf.device('/GPU:0'):
            # Simple matrix multiplication
            a = tf.random.normal([1000, 1000])
            b = tf.random.normal([1000, 1000])
            c = tf.matmul(a, b)
            print("✅ GPU computation test PASSED!")
            print(f"   Result shape: {c.shape}")
    except Exception as e:
        print(f"❌ GPU computation test FAILED: {e}")
else:
    print("\n❌ NO GPU DETECTED!")
    print("\nPossible reasons:")
    print("  1. CUDA/cuDNN not installed properly")
    print("  2. GPU drivers outdated")
    print("  3. TensorFlow not built with GPU support")
    print("\nTensorFlow will use CPU for training.")

# Memory info
print("\n" + "="*70)
print("MEMORY CONFIGURATION")
print("="*70)

if gpus:
    try:
        # Set memory growth
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print("✅ Memory growth enabled (recommended for RTX 4060)")
    except RuntimeError as e:
        print(f"⚠️  Could not set memory growth: {e}")

print("\n" + "="*70)
print("RECOMMENDATION")
print("="*70)

if gpus:
    print("✅ Your system is ready for GPU-accelerated training!")
    print("   Training will be 5-10x faster than CPU.")
    print("\n   Run: python train.py")
else:
    print("⚠️  GPU not detected. Training will use CPU.")
    print("   This is slower but will still work.")
    print("\n   To enable GPU:")
    print("   1. Update NVIDIA drivers")
    print("   2. Install CUDA Toolkit 12.x")
    print("   3. Reinstall TensorFlow")

print("="*70)

