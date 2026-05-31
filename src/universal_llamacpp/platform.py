from __future__ import annotations
import socket, subprocess
from dataclasses import dataclass
from pathlib import Path
from .utils import runtime_root

@dataclass
class PlatformInfo:
    name: str; root: Path; input_dirs: list[Path]; has_kaggle_secrets: bool; has_colab: bool; has_gpu: bool; internet_ok: bool

def _internet_ok(host='github.com') -> bool:
    try: socket.gethostbyname(host); return True
    except Exception: return False

def detect_platform() -> PlatformInfo:
    if Path('/kaggle/working').exists():
        name='kaggle'; root=Path('/kaggle/working'); inputs=[Path('/kaggle/input')]; ks=True; colab=False
    elif Path('/content').exists():
        name='colab'; root=Path('/content'); inputs=[Path('/content'),Path('/content/drive/MyDrive')]; ks=False; colab=True
    else:
        name='local'; root=runtime_root(); inputs=[root]; ks=False; colab=False
    gpu=subprocess.run(['bash','-lc','command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1'], check=False).returncode==0
    return PlatformInfo(name,root,inputs,ks,colab,gpu,_internet_ok())

def print_environment() -> PlatformInfo:
    info=detect_platform(); print('===== PLATFORM ====='); print(info)
    print('\n===== SYSTEM ====='); subprocess.run(['bash','-lc','uname -a; python --version; pwd'], check=False)
    print('\n===== GPU ====='); subprocess.run(['bash','-lc','nvidia-smi || true'], check=False)
    print('\n===== STORAGE ====='); subprocess.run(['bash','-lc',f'df -h {info.root} /tmp 2>/dev/null || df -h'], check=False)
    print('\n===== INTERNET ====='); print('github.com DNS:', 'OK' if info.internet_ok else 'FAILED')
    return info
