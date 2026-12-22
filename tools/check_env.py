"""
Environment check utility — checks versions of Python, PyTorch, Ultralytics, and other dependencies.

Usage:
    python tools/check_env.py
"""
import sys
import torch
import psutil
import platform
from importlib.metadata import version as get_version


def print_environment():
    print("=" * 50)
    print("🔧 Hardware Environment Information")
    print("=" * 50)

    # CPU information (Windows-compatible version)
    try:
        print(f"CPU model: {platform.processor()}")
    except Exception as e:
        print(f"CPU model: Failed to retrieve: {e}")
    print(f"CPU core count: {psutil.cpu_count(logical=False)} (Physical) / {psutil.cpu_count(logical=True)} (Logical)")

    # Memory information
    mem = psutil.virtual_memory()
    print(f"Total memory: {mem.total / (1024**3):.2f} GB")
    print(f"Available memory: {mem.available / (1024**3):.2f} GB")

    # GPU information (if available)
    if torch.cuda.is_available():
        print(f"\nGPU model: {torch.cuda.get_device_name(0)}")
        print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.2f} GB")
        print("CUDA available: ✅ Yes")
    else:
        print("\nGPU: ❌ No CUDA-capable GPU detected")

    print("\n" + "=" * 50)
    print("📦 Software Environment Information")
    print("=" * 50)
    print(f"Operating system: {platform.system()} {platform.release()}")
    print(f"Python version: {sys.version.split()[0]}")
    print(f"PyTorch version: {torch.__version__}")

    # Ultralytics version retrieval (general compatibility)
    try:
        ultralytics_ver = get_version("ultralytics")
        print(f"Ultralytics YOLO version: {ultralytics_ver}")
    except Exception as e:
        print(f"Ultralytics YOLO version: Failed to retrieve: {e}")

    print(f"CUDA version (used to build PyTorch): {torch.version.cuda}")  # type: ignore[attr-defined]
    print(f"cuDNN version: {torch.backends.cudnn.version()}")


if __name__ == "__main__":
    print_environment()
