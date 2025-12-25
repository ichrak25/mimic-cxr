#!/usr/bin/env python3
"""
Fix PyTorch and NumPy Version Issues
====================================
Fixes the version conflicts for GTX 1650 with CUDA 11.2
"""

import subprocess
import sys


def fix_environment():
    """Fix the environment by reinstalling correct versions"""

    print("=" * 70)
    print("🔧 Fixing PyTorch and NumPy Version Issues")
    print("=" * 70)

    print("\n📋 Issues detected:")
    print("   ❌ PyTorch 2.0.1 (need 2.1+)")
    print("   ❌ NumPy 2.2.6 (need <2.0)")
    print("   ❌ CUDA 11.7 (you have 11.2)")

    print("\n💡 Solution:")
    print("   1. Downgrade NumPy to 1.x")
    print("   2. Install PyTorch 2.1+ with CUDA 11.8 (backward compatible)")

    # Ask for confirmation
    print("\n" + "=" * 70)
    response = input("Proceed with fixing? (yes/no): ").strip().lower()

    if response != 'yes':
        print("❌ Cancelled")
        return False

    print("\n🚀 Starting fixes...")

    # Step 1: Downgrade NumPy
    print("\n1️⃣ Fixing NumPy...")
    try:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "numpy<2.0", "--force-reinstall"],
            check=True
        )
        print("   ✅ NumPy downgraded to 1.x")
    except subprocess.CalledProcessError as e:
        print(f"   ❌ Failed to fix NumPy: {e}")
        return False

    # Step 2: Uninstall old PyTorch
    print("\n2️⃣ Removing old PyTorch...")
    try:
        subprocess.run(
            [sys.executable, "-m", "pip", "uninstall", "torch", "torchvision", "torchaudio", "-y"],
            check=True
        )
        print("   ✅ Old PyTorch removed")
    except subprocess.CalledProcessError as e:
        print(f"   ⚠️  PyTorch uninstall warning: {e}")

    # Step 3: Install PyTorch 2.1+ with CUDA 11.8
    print("\n3️⃣ Installing PyTorch 2.1+ with CUDA 11.8...")
    print("   This may take 5-10 minutes...")
    try:
        subprocess.run(
            [sys.executable, "-m", "pip", "install",
             "torch", "torchvision", "torchaudio",
             "--index-url", "https://download.pytorch.org/whl/cu118"],
            check=True
        )
        print("   ✅ PyTorch 2.1+ installed")
    except subprocess.CalledProcessError as e:
        print(f"   ❌ Failed to install PyTorch: {e}")
        return False

    # Step 4: Verify installation
    print("\n4️⃣ Verifying installation...")
    try:
        import torch
        import numpy as np

        print(f"   ✅ PyTorch version: {torch.__version__}")
        print(f"   ✅ NumPy version: {np.__version__}")
        print(f"   ✅ CUDA available: {torch.cuda.is_available()}")

        if torch.cuda.is_available():
            print(f"   ✅ CUDA version: {torch.version.cuda}")
            print(f"   ✅ GPU: {torch.cuda.get_device_name(0)}")

            # Test GPU
            x = torch.randn(100, 100).cuda()
            y = x * 2
            print(f"   ✅ GPU test successful!")

        return True

    except Exception as e:
        print(f"   ❌ Verification failed: {e}")
        return False

    print("\n" + "=" * 70)
    print("✅ All fixes complete!")
    print("=" * 70)


if __name__ == "__main__":
    success = fix_environment()

    if success:
        print("\n🎉 Environment fixed successfully!")
        print("\n📝 Next steps:")
        print("   1. Close this terminal")
        print("   2. Open a NEW terminal (important!)")
        print("   3. Activate environment: conda activate D:\\conda_envs\\mimic_cxr")
        print("   4. Test: python check_gpu.py")
        print("   5. Test: python medsiglip_model.py")
        print("\n⚠️  IMPORTANT: Must restart terminal for changes to take effect!")
    else:
        print("\n❌ Fix failed. Please check errors above.")
        print("\nManual fix:")
        print("   pip install numpy<2.0 --force-reinstall")
        print("   pip uninstall torch torchvision torchaudio -y")
        print("   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118")