#!/usr/bin/env python3
"""
Quick GPU Information Check
===========================
Run this to see your GPU details before installation
"""

import subprocess
import sys


def check_gpu():
    print("=" * 70)
    print("🔍 GPU Information")
    print("=" * 70)

    # Check if nvidia-smi exists
    try:
        result = subprocess.run(
            ['nvidia-smi'],
            capture_output=True,
            text=True,
            timeout=5
        )

        if result.returncode == 0:
            print("\n✅ NVIDIA GPU Detected!\n")
            print(result.stdout)
        else:
            print("\n❌ No NVIDIA GPU detected")
            print("   You have CPU only - training will be slower")

    except FileNotFoundError:
        print("\n❌ nvidia-smi not found")
        print("   Either:")
        print("   1. No NVIDIA GPU installed")
        print("   2. NVIDIA drivers not installed")
        print("\n   If you have an NVIDIA GPU, install drivers from:")
        print("   https://www.nvidia.com/download/index.aspx")

    except Exception as e:
        print(f"\n❌ Error checking GPU: {e}")

    # Try to check with PyTorch if installed
    print("\n" + "=" * 70)
    print("🔍 PyTorch GPU Status (if installed)")
    print("=" * 70)

    try:
        import torch
        print(f"\n✅ PyTorch is installed")
        print(f"   Version: {torch.__version__}")
        print(f"   CUDA available: {torch.cuda.is_available()}")

        if torch.cuda.is_available():
            print(f"   CUDA version: {torch.version.cuda}")
            print(f"   GPU count: {torch.cuda.device_count()}")
            for i in range(torch.cuda.device_count()):
                print(f"   GPU {i}: {torch.cuda.get_device_name(i)}")
                props = torch.cuda.get_device_properties(i)
                print(f"      Memory: {props.total_memory / 1e9:.2f} GB")
        else:
            print(f"   ⚠️  PyTorch installed but can't use GPU")
            print(f"   Need to reinstall PyTorch with GPU support")

    except ImportError:
        print("\n❌ PyTorch not installed yet")
        print("   Run install_medsiglip_gpu_aware.py to install")

    print("\n" + "=" * 70)


if __name__ == "__main__":
    check_gpu()