import os
import sys
import platform
import subprocess
import socket
from dataclasses import dataclass, field
from typing import List, Dict, Any

@dataclass
class PlatformInfo:
    environment: str            # "colab", "kaggle", "generic"
    os_name: str                # "linux", "windows", "darwin"
    gpus: List[Dict[str, Any]] = field(default_factory=list) # {"name": str, "vram_total_mb": int, "vram_free_mb": int}
    disk_free_gb: float = 0.0
    disk_total_gb: float = 0.0
    has_internet: bool = False
    has_cuda: bool = False

def detect_platform() -> PlatformInfo:
    """
    Detects the current runtime environment (Kaggle, Colab, Generic),
    operating system, GPU hardware via nvidia-smi, disk statistics,
    and internet connectivity.
    """
    # 1. Environment Detection
    if "google.colab" in sys.modules or os.path.exists("/content"):
        env = "colab"
    elif "KAGGLE_KERNEL_RUN_TYPE" in os.environ or os.path.exists("/kaggle/working"):
        env = "kaggle"
    else:
        env = "generic"

    # 2. OS Identification
    os_system = platform.system().lower()  # "linux", "windows", "darwin"

    # 3. Internet Connectivity Check
    has_internet = False
    for host, port in [("8.8.8.8", 53), ("1.1.1.1", 53), ("github.com", 443)]:
        try:
            socket.setdefaulttimeout(2.0)
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.connect((host, port))
                has_internet = True
                break
        except (socket.timeout, socket.error):
            continue

    # 4. Storage Diagnostic
    # Select appropriate working directory based on environment
    if env == "kaggle":
        working_dir = "/kaggle/working"
    elif env == "colab":
        working_dir = "/content"
    else:
        working_dir = os.getcwd()

    disk_free = 0.0
    disk_total = 0.0
    try:
        import psutil
        usage = psutil.disk_usage(working_dir)
        disk_free = usage.free / (1024 ** 3)
        disk_total = usage.total / (1024 ** 3)
    except Exception:
        # Fallback to os.statvfs if psutil fails on Unix systems
        if hasattr(os, "statvfs"):
            try:
                st = os.statvfs(working_dir)
                disk_free = (st.f_bavail * st.f_frsize) / (1024 ** 3)
                disk_total = (st.f_blocks * st.f_frsize) / (1024 ** 3)
            except Exception:
                pass

    # 5. GPU & CUDA Specs Diagnostics
    gpus = []
    has_cuda = False
    
    # Try calling nvidia-smi directly
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=5
        )
        if res.returncode == 0:
            lines = res.stdout.strip().split("\n")
            for line in lines:
                if not line.strip():
                    continue
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 3:
                    gpu_name = parts[0]
                    try:
                        total_vram = int(parts[1])
                        free_vram = int(parts[2])
                    except ValueError:
                        total_vram = 0
                        free_vram = 0
                    
                    gpus.append({
                        "name": gpu_name,
                        "vram_total_mb": total_vram,
                        "vram_free_mb": free_vram
                    })
            if gpus:
                has_cuda = True
    except Exception:
        pass

    # Fallback/Supplemental check using torch if it's imported (optional)
    if not has_cuda:
        # If nvidia-smi failed or wasn't found, check if torch knows about CUDA
        if "torch" in sys.modules:
            try:
                import torch
                if torch.cuda.is_available():
                    has_cuda = True
                    for i in range(torch.cuda.device_count()):
                        name = torch.cuda.get_device_name(i)
                        total_mem = torch.cuda.get_device_properties(i).total_memory / (1024 * 1024)
                        gpus.append({
                            "name": name,
                            "vram_total_mb": int(total_mem),
                            "vram_free_mb": int(total_mem) # Estimate same
                        })
            except Exception:
                pass

    return PlatformInfo(
        environment=env,
        os_name=os_system,
        gpus=gpus,
        disk_free_gb=round(disk_free, 2),
        disk_total_gb=round(disk_total, 2),
        has_internet=has_internet,
        has_cuda=has_cuda
    )
