#!/usr/bin/env python3
"""
Clear GPU Memory and Check Usage
=================================
Identifies what's using your GPU and helps free memory
"""

import subprocess
import sys


def check_gpu_processes():
    """Check what's using the GPU"""

    print("=" * 70)
    print("🔍 Checking GPU Memory Usage")
    print("=" * 70)

    try:
        result = subprocess.run(
            ['nvidia-smi'],
            capture_output=True,
            text=True,
            timeout=5
        )

        if result.returncode == 0:
            print("\n" + result.stdout)

            # Parse to find processes
            lines = result.stdout.split('\n')
            processes = []
            in_processes = False

            for line in lines:
                if 'Processes:' in line:
                    in_processes = True
                elif in_processes and '|' in line and 'N/A' not in line:
                    processes.append(line)

            if processes:
                print("\n⚠️  Applications using GPU:")
                apps_to_close = []
                for proc in processes:
                    if 'python' not in proc.lower():
                        parts = proc.split()
                        if len(parts) > 0:
                            for part in parts:
                                if '.exe' in part or 'Copilot' in part or 'claude' in part or 'edge' in part:
                                    apps_to_close.append(part)

                if apps_to_close:
                    print("\n💡 Recommend closing these apps:")
                    for app in set(apps_to_close):
                        print(f"   - {app}")
                    print("\n   Close them to free ~300-500 MB GPU memory!")
            else:
                print("\n✅ No heavy GPU processes detected")

    except Exception as e:
        print(f"❌ Error: {e}")


def get_pytorch_memory_summary():
    """Show PyTorch memory usage"""

    print("\n" + "=" * 70)
    print("🧠 PyTorch GPU Memory")
    print("=" * 70)

    try:
        import torch

        if torch.cuda.is_available():
            print(f"\n📊 GPU 0: {torch.cuda.get_device_name(0)}")

            # Total memory
            total = torch.cuda.get_device_properties(0).total_memory / 1e9

            # Allocated
            allocated = torch.cuda.memory_allocated(0) / 1e9

            # Reserved
            reserved = torch.cuda.memory_reserved(0) / 1e9

            # Free
            free = total - reserved

            print(f"   Total:     {total:.2f} GB")
            print(f"   Allocated: {allocated:.2f} GB")
            print(f"   Reserved:  {reserved:.2f} GB")
            print(f"   Free:      {free:.2f} GB")

            if allocated > 0:
                print(f"\n⚠️  PyTorch already using {allocated:.2f} GB!")
                print(f"   Run: torch.cuda.empty_cache()")

            return allocated, reserved, free
        else:
            print("❌ CUDA not available")
            return 0, 0, 0

    except ImportError:
        print("❌ PyTorch not installed")
        return 0, 0, 0


def suggest_solutions(allocated, reserved, free):
    """Suggest solutions based on memory state"""

    print("\n" + "=" * 70)
    print("💡 Solutions")
    print("=" * 70)

    if free < 2.5:
        print("\n⚠️  Less than 2.5 GB free - model won't fit!")
        print("\n🔧 Required actions:")
        print("   1. Close these GPU apps:")
        print("      - Microsoft Copilot")
        print("      - Claude Desktop App")
        print("      - Edge/Chrome with hardware acceleration")
        print("      - Windows Terminal (if multiple instances)")
        print("      - Any running Jupyter notebooks")

        print("\n   2. Restart your PC (nuclear option)")
        print("      This clears ALL GPU memory")

        print("\n   3. Or use CPU training (VERY slow)")
        print("      Set: 'device': 'cpu' in config")

    elif free < 3.0:
        print("\n⚠️  Tight on memory - may need adjustments")
        print("\n💡 Try:")
        print("   1. Close background GPU apps")
        print("   2. Reduce batch_size to 2")
        print("   3. Set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True")
    else:
        print("\n✅ Sufficient memory available")
        print("\n💡 If still getting OOM:")
        print("   1. Restart terminal (fresh session)")
        print("   2. Close other Python processes")


def main():
    print("=" * 70)
    print("🔧 GPU Memory Diagnostic")
    print("=" * 70)

    # Check GPU processes
    check_gpu_processes()

    # Check PyTorch memory
    allocated, reserved, free = get_pytorch_memory_summary()

    # Suggest solutions
    suggest_solutions(allocated, reserved, free)

    print("\n" + "=" * 70)
    print("📋 Quick Actions")
    print("=" * 70)
    print("\n1. Close GPU applications listed above")
    print("2. Run: nvidia-smi")
    print("3. Verify free memory > 3 GB")
    print("4. Try training again")
    print("\n" + "=" * 70)


if __name__ == "__main__":
    main()