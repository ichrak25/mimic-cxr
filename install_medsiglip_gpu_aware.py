#!/usr/bin/env python3
"""
GPU Detection and Proper Installation Script
============================================
Detects your GPU and installs the correct PyTorch version
"""

import subprocess
import sys
import platform


def detect_gpu():
    """Detect NVIDIA GPU and CUDA version"""

    print("=" * 70)
    print("🔍 Detecting GPU Configuration")
    print("=" * 70)

    gpu_info = {
        'has_nvidia': False,
        'cuda_version': None,
        'gpu_name': None,
        'gpu_memory': None
    }

    # Try to detect NVIDIA GPU
    try:
        # Try nvidia-smi command
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader'],
            capture_output=True,
            text=True,
            timeout=5
        )

        if result.returncode == 0:
            gpu_info['has_nvidia'] = True
            output = result.stdout.strip().split(',')
            if len(output) >= 2:
                gpu_info['gpu_name'] = output[0].strip()
                gpu_info['gpu_memory'] = output[1].strip()

            print(f"\n✅ NVIDIA GPU Detected!")
            print(f"   GPU: {gpu_info['gpu_name']}")
            print(f"   Memory: {gpu_info['gpu_memory']}")

    except (FileNotFoundError, subprocess.TimeoutExpired):
        print("\n❌ No NVIDIA GPU detected or nvidia-smi not found")

    # Try to get CUDA version
    if gpu_info['has_nvidia']:
        try:
            result = subprocess.run(
                ['nvidia-smi'],
                capture_output=True,
                text=True,
                timeout=5
            )

            if result.returncode == 0:
                # Parse CUDA version from nvidia-smi output
                for line in result.stdout.split('\n'):
                    if 'CUDA Version:' in line:
                        cuda_version = line.split('CUDA Version:')[1].strip().split()[0]
                        gpu_info['cuda_version'] = cuda_version
                        print(f"   CUDA Version: {cuda_version}")
                        break

        except:
            pass

    return gpu_info


def get_pytorch_install_command(gpu_info):
    """Get the correct PyTorch installation command"""

    print("\n" + "=" * 70)
    print("📦 Determining Correct PyTorch Installation")
    print("=" * 70)

    if not gpu_info['has_nvidia']:
        # CPU-only version
        print("\n⚠️  No NVIDIA GPU detected - installing CPU-only PyTorch")
        print("   Note: Training will be MUCH slower (~10-20x)")
        return "pip install torch torchvision torchaudio"

    # GPU version
    cuda_version = gpu_info['cuda_version']

    print(f"\n✅ Installing GPU-accelerated PyTorch")
    print(f"   Detected CUDA: {cuda_version}")

    # Determine PyTorch CUDA version to install
    if cuda_version:
        cuda_major = int(cuda_version.split('.')[0])
        cuda_minor = int(cuda_version.split('.')[1])

        # Map CUDA version to PyTorch installation
        if cuda_major >= 12:
            pytorch_cuda = "cu121"  # CUDA 12.1
            print(f"   Installing: PyTorch with CUDA 12.1 support")
        elif cuda_major == 11 and cuda_minor >= 8:
            pytorch_cuda = "cu118"  # CUDA 11.8
            print(f"   Installing: PyTorch with CUDA 11.8 support")
        elif cuda_major == 11:
            pytorch_cuda = "cu117"  # CUDA 11.7
            print(f"   Installing: PyTorch with CUDA 11.7 support")
        else:
            pytorch_cuda = "cu118"  # Default to 11.8
            print(f"   Installing: PyTorch with CUDA 11.8 support (default)")
    else:
        # Couldn't detect version, use most common
        pytorch_cuda = "cu118"
        print(f"   ⚠️  Couldn't detect exact CUDA version")
        print(f"   Installing: PyTorch with CUDA 11.8 (most compatible)")

    install_cmd = f"pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/{pytorch_cuda}"

    return install_cmd


def recommend_batch_size(gpu_info):
    """Recommend batch size based on GPU memory"""

    if not gpu_info['has_nvidia']:
        return 2, "CPU - very small batch"

    memory_str = gpu_info.get('gpu_memory', '0 MiB')

    # Extract memory in MB
    try:
        memory_mb = int(''.join(filter(str.isdigit, memory_str)))
        memory_gb = memory_mb / 1024

        if memory_gb >= 16:
            return 32, "16+ GB - large batch"
        elif memory_gb >= 12:
            return 24, "12-16 GB - good batch"
        elif memory_gb >= 8:
            return 16, "8-12 GB - standard batch"
        elif memory_gb >= 6:
            return 12, "6-8 GB - medium batch"
        elif memory_gb >= 4:
            return 8, "4-6 GB - small batch"
        else:
            return 4, "< 4 GB - very small batch"
    except:
        return 16, "Unknown - default batch"


def install_packages(pytorch_command):
    """Install all required packages"""

    print("\n" + "=" * 70)
    print("📥 Installing Required Packages")
    print("=" * 70)

    packages_to_install = [
        ("PyTorch", pytorch_command),
        ("Transformers", "pip install transformers>=4.40.0"),
        ("Hugging Face Hub", "pip install huggingface-hub"),
        ("Timm", "pip install timm"),
        ("Pillow", "pip install Pillow --upgrade"),
        ("Other utilities", "pip install tqdm scikit-learn pandas numpy matplotlib seaborn")
    ]

    for package_name, command in packages_to_install:
        print(f"\n📦 Installing {package_name}...")
        try:
            subprocess.run(command, shell=True, check=True)
            print(f"   ✅ {package_name} installed successfully")
        except subprocess.CalledProcessError as e:
            print(f"   ❌ Failed to install {package_name}")
            print(f"   Error: {e}")
            return False

    return True


def verify_installation(gpu_info):
    """Verify PyTorch installation and GPU availability"""

    print("\n" + "=" * 70)
    print("🔍 Verifying Installation")
    print("=" * 70)

    try:
        import torch

        print(f"\n✅ PyTorch installed successfully")
        print(f"   Version: {torch.__version__}")
        print(f"   CUDA available: {torch.cuda.is_available()}")

        if torch.cuda.is_available():
            print(f"   CUDA version (PyTorch): {torch.version.cuda}")
            print(f"   GPU device: {torch.cuda.get_device_name(0)}")
            print(f"   GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

            # Test GPU
            print(f"\n🧪 Testing GPU with sample tensor...")
            x = torch.randn(1000, 1000).cuda()
            y = torch.randn(1000, 1000).cuda()
            z = torch.matmul(x, y)
            print(f"   ✅ GPU computation successful!")

        else:
            if gpu_info['has_nvidia']:
                print(f"\n⚠️  WARNING: GPU detected but PyTorch can't use it!")
                print(f"   This usually means:")
                print(f"   1. Wrong CUDA version installed")
                print(f"   2. CUDA drivers need update")
                print(f"   3. PyTorch installed without GPU support")
            else:
                print(f"\n   ℹ️  Running on CPU (no GPU available)")

        return True

    except ImportError:
        print(f"\n❌ PyTorch not installed correctly")
        return False
    except Exception as e:
        print(f"\n❌ Error during verification: {e}")
        return False


def create_config_recommendations(gpu_info):
    """Create a config file with recommendations"""

    print("\n" + "=" * 70)
    print("📝 Creating Configuration Recommendations")
    print("=" * 70)

    batch_size, reason = recommend_batch_size(gpu_info)
    freeze_encoder = batch_size <= 8  # Freeze if GPU memory is limited

    config_text = f"""
# ============================================================================
# Recommended Configuration for Your System
# ============================================================================

GPU Configuration:
  - GPU: {gpu_info.get('gpu_name', 'CPU only')}
  - Memory: {gpu_info.get('gpu_memory', 'N/A')}
  - CUDA: {gpu_info.get('cuda_version', 'N/A')}

Recommended Training Settings:
  - batch_size: {batch_size} ({reason})
  - freeze_encoder: {freeze_encoder} ({'Save memory' if freeze_encoder else 'Better performance'})
  - num_workers: {min(4, batch_size // 4)}

Edit these values in train_image_model.py:

CONFIG = {{
    'batch_size': {batch_size},
    'freeze_encoder': {freeze_encoder},
    'num_workers': {min(4, batch_size // 4)},
    'num_epochs': 20,
    'learning_rate': 2e-5,
}}

Expected Training Time:
  - Per epoch: ~{15 if gpu_info['has_nvidia'] else 120} minutes
  - Total (20 epochs): ~{5 if gpu_info['has_nvidia'] else 40} hours

Memory Usage Estimate:
  - Model: ~1.5 GB
  - Data per batch: ~{batch_size * 0.05:.1f} GB
  - Total: ~{1.5 + batch_size * 0.05:.1f} GB

If you get "CUDA out of memory" errors:
  1. Reduce batch_size (try {batch_size // 2})
  2. Set freeze_encoder=True
  3. Reduce num_workers to 0 or 2
"""

    with open('GPU_CONFIG_RECOMMENDATIONS.txt', 'w') as f:
        f.write(config_text)

    print(config_text)

    print(f"\n💾 Recommendations saved to: GPU_CONFIG_RECOMMENDATIONS.txt")


def main():
    """Main installation workflow"""

    print("=" * 70)
    print("🚀 MedSigLIP Installation with GPU Detection")
    print("=" * 70)
    print(f"\nPlatform: {platform.system()}")
    print(f"Python: {sys.version.split()[0]}")

    # Step 1: Detect GPU
    gpu_info = detect_gpu()

    # Step 2: Get correct PyTorch command
    pytorch_command = get_pytorch_install_command(gpu_info)

    print(f"\n📋 Installation command:")
    print(f"   {pytorch_command}")

    # Ask for confirmation
    print("\n" + "=" * 70)
    response = input("Proceed with installation? (yes/no): ").strip().lower()

    if response != 'yes':
        print("\n❌ Installation cancelled")
        return

    # Step 3: Install packages
    success = install_packages(pytorch_command)

    if not success:
        print("\n❌ Installation failed. Please check errors above.")
        return

    # Step 4: Verify installation
    verify_success = verify_installation(gpu_info)

    if not verify_success:
        print("\n⚠️  Installation completed but verification failed")
        print("   Please check the errors above")

    # Step 5: Create recommendations
    create_config_recommendations(gpu_info)

    # Final summary
    print("\n" + "=" * 70)
    print("✅ Installation Complete!")
    print("=" * 70)

    if gpu_info['has_nvidia']:
        print("\n🎉 GPU-accelerated PyTorch installed successfully!")
        print(f"   GPU: {gpu_info['gpu_name']}")
        print(f"   Ready for fast training!")
    else:
        print("\n⚠️  CPU-only PyTorch installed")
        print("   Training will be slower but will still work")

    print("\n📝 Next steps:")
    print("   1. Review: GPU_CONFIG_RECOMMENDATIONS.txt")
    print("   2. Update: train_image_model.py with recommended settings")
    print("   3. Test: python medsiglip_model.py")
    print("   4. Train: python train_image_model.py")

    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()