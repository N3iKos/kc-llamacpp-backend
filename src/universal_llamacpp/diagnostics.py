import os
import sys
import psutil
import json
import time
import requests
from typing import List, Dict, Any, Optional

from .platform import detect_platform, PlatformInfo
from .server import get_state_file_path, get_log_file_path, read_runtime_state
from .tunnels import get_cf_log_path, get_ngrok_log_path

def tail_file(file_path: str, lines_count: int = 100) -> str:
    """Safely reads the last N lines of a file."""
    if not os.path.exists(file_path):
        return f"Log file not found: {file_path}"
        
    try:
        with open(file_path, "r", errors="ignore") as f:
            lines = f.readlines()
            last_lines = lines[-lines_count:]
            return "".join(last_lines)
    except Exception as e:
        return f"Error reading log file: {e}"


def print_environment() -> None:
    """Prints system environment details."""
    plat = detect_platform()
    print("=" * 60)
    print("ENVIRONMENT DIAGNOSTICS")
    print("=" * 60)
    print(f"Platform Environment: {plat.environment.upper()}")
    print(f"Operating System:     {plat.os_name.upper()} ({sys.platform})")
    print(f"Python Version:       {sys.version.split()[0]}")
    print(f"CPU Core Count:       {psutil.cpu_count(logical=False)} Physical, {psutil.cpu_count(logical=True)} Logical")
    print(f"RAM Available:        {round(psutil.virtual_memory().available / (1024**3), 2)} GB / {round(psutil.virtual_memory().total / (1024**3), 2)} GB")
    print("-" * 60)


def print_gpu() -> None:
    """Prints GPU configurations."""
    plat = detect_platform()
    print("GPU CONFIGURATIONS")
    print("-" * 60)
    print(f"CUDA Hardware Found:  {plat.has_cuda}")
    if plat.gpus:
        for idx, g in enumerate(plat.gpus):
            print(f"  GPU [{idx}]: {g.get('name')}")
            print(f"    - Total VRAM: {g.get('vram_total_mb')} MB")
            print(f"    - Free VRAM:  {g.get('vram_free_mb')} MB")
    else:
        print("  No Nvidia CUDA GPU detected. Processing will run entirely on CPU.")
    print("-" * 60)


def print_storage() -> None:
    """Prints storage diagnostics."""
    plat = detect_platform()
    print("STORAGE STATISTICS")
    print("-" * 60)
    print(f"Working Directory Space: {plat.disk_free_gb} GB free of {plat.disk_total_gb} GB total")
    if plat.disk_free_gb < 5.0:
        print("  [WARNING] Disk space is extremely low (< 5GB free). Model downloads may fail!")
    print("-" * 60)


def print_runtime_state() -> None:
    """Prints the cached server operational state."""
    state = read_runtime_state()
    print("SERVER RUNTIME STATE")
    print("-" * 60)
    if state:
        print(json.dumps(state, indent=2))
    else:
        print("  No active server runtime state found (Server is not running or has been stopped).")
    print("-" * 60)


def print_processes() -> None:
    """Lists running llama-server, cloudflared, or ngrok processes."""
    print("BACKGROUND PROCESS SCAN")
    print("-" * 60)
    found = False
    
    for proc in psutil.process_iter(["pid", "name", "create_time"]):
        try:
            name = proc.info["name"] or ""
            name_lower = name.lower()
            if "llama-server" in name_lower or "llama_server" in name_lower or "cloudflared" in name_lower or "ngrok" in name_lower:
                uptime = round(time.time() - proc.info["create_time"], 1)
                print(f"  PID {proc.info['pid']} | {name} | Uptime: {uptime}s")
                found = True
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
            
    if not found:
        print("  No active llama-server, cloudflared, or ngrok processes found on the system.")
    print("-" * 60)


def print_server_log(lines: int = 200) -> None:
    """Tails and prints the server log."""
    path = get_log_file_path()
    print(f"SERVER LOG TRAIL (Last {lines} lines)")
    print("=" * 60)
    print(tail_file(path, lines))
    print("=" * 60)


def print_tunnel_log(lines: int = 150) -> None:
    """Tails and prints the active tunnel log."""
    state = read_runtime_state()
    provider = state.get("tunnel_provider", "none")
    
    if provider == "cloudflare":
        path = get_cf_log_path()
    elif provider == "ngrok":
        path = get_ngrok_log_path()
    else:
        print("No active tunnel provider log configured.")
        return

    print(f"TUNNEL LOG TRAIL ({provider.upper()}) (Last {lines} lines)")
    print("=" * 60)
    print(tail_file(path, lines))
    print("=" * 60)


def test_public_urls() -> None:
    """Tests if the public url is reachable externally."""
    state = read_runtime_state()
    url = state.get("public_url")
    if not url:
        print("No active public URL found to verify.")
        return

    health_url = f"{url.rstrip('/')}/health"
    print(f"Testing public URL reachability: {health_url}")
    try:
        res = requests.get(health_url, timeout=5)
        print(f"  Response Status Code: {res.status_code}")
        print(f"  Response Body:        {res.text.strip()}")
        if res.status_code == 200:
            print("  SUCCESS: Public endpoint is fully functional and reachable!")
        else:
            print("  WARNING: Public URL returned a non-200 status code. Tunnel may be throttled.")
    except Exception as e:
        print(f"  [ERROR] Public URL is unreachable: {e}")
        print("  Check if the tunnel process is alive or if you are hit by a regional DNS/adblock block.")


def print_status() -> None:
    """Full printable summary of the platform, server, and storage status."""
    print_environment()
    print_gpu()
    print_storage()
    print_processes()
    print_runtime_state()


def diagnose_error() -> None:
    """
    Analyzes log files and environmental parameters to pinpoint exact failure causes
    and prints detailed, user-friendly troubleshooting instructions.
    """
    print("\n" + "=" * 60)
    print("AUTOMATED FAULT DIAGNOSIS REPORT")
    print("=" * 60)
    
    plat = detect_platform()
    state = read_runtime_state()
    server_log_path = get_log_file_path()
    
    # Check 1: Internet Access
    if not plat.has_internet:
        print("[CRITICAL] NO SYSTEM INTERNET CONNECTIVITY")
        print("  - Diagnosis: The environment is running offline or outbound ports are blocked.")
        print("  - Action Needed: Please turn on 'Internet' toggle in your Kaggle settings panel.")
        print("  - Manual Path: Switch PrebuiltConfig & AssetConfig sources to 'kaggle_dataset' to serve offline.")
        print("-" * 60)
        return

    # Check 2: GPU Access
    if not plat.has_cuda:
        print("[WARNING] NO CUDA COMPATIBLE GPU DETECTED")
        print("  - Diagnosis: System is running on CPU-only container.")
        print("  - Performance Impact: Token generation speeds will be extremely slow.")
        print("  - Action Needed: In Colab, go to 'Runtime' -> 'Change runtime type' and select a GPU T4/L4 accelerator.")

    # Check 3: Background crash diagnosis
    pid = state.get("pid")
    if pid:
        if not psutil.pid_exists(pid):
            print("[CRITICAL] SERVER LAUNCHED BUT PROCESS CRASHED IMMEDIATELY")
            print("  - Diagnosis: The background process died during startup.")
            print("  - Let's scan the last 15 lines of the server log to extract error details:")
            print("-" * 60)
            log_tail = tail_file(server_log_path, 15)
            print(log_tail)
            print("-" * 60)
            
            # Sub-analysis of typical error substrings
            if "out of memory" in log_tail.lower() or "oom" in log_tail.lower() or "allocate" in log_tail.lower():
                print("  => ROOT CAUSE: Out of VRAM (OOM).")
                print("     Resolution: Reduce 'ctx_size' (e.g. from 8192 to 2048) or decrease 'gpu_layers' or increase 'batch_size'.")
            elif "not found" in log_tail.lower() or "cannot open shared object" in log_tail.lower() or ".so" in log_tail:
                print("  => ROOT CAUSE: Shared Libraries (.so) Linkage Error.")
                print("     Resolution: The prebuilt is compiled for a different CUDA version. Try setting PrebuiltConfig.source to 'auto'.")
            elif "invalid model" in log_tail.lower() or "magic" in log_tail.lower() or "version" in log_tail.lower():
                print("  => ROOT CAUSE: Corrupted GGUF file or wrong format.")
                print("     Resolution: Force redownload your model or verify if it is an actual GGUF format.")
            else:
                print("  => ROOT CAUSE: Upstream llama-server execution fault. See logs above.")
            print("-" * 60)
            return
            
    # Check 4: Check if server is starting but stuck
    if state and state.get("status") == "starting":
        print("[INFO] SERVER IS ACTIVELY LOADING MODEL")
        print("  - Diagnosis: llama-server is currently loading weights into RAM/VRAM.")
        print("  - Action Needed: Loading large models can take 1-3 minutes. Please wait for health checks to complete.")
        print("-" * 60)
        return

    # Check 5: Tunnel issues
    tunnel_provider = state.get("tunnel_provider", "none")
    public_url = state.get("public_url")
    if tunnel_provider != "none" and not public_url:
        print("[CRITICAL] TUNNEL LAUNCHED BUT FAILING TO OBTAIN ENDPOINT")
        print(f"  - Diagnosis: Background {tunnel_provider} tunnel is not reporting active URLs.")
        print("  - Let's check the tunnel log trail:")
        print("-" * 60)
        if tunnel_provider == "cloudflare":
            print(tail_file(get_cf_log_path(), 15))
        else:
            print(tail_file(get_ngrok_log_path(), 15))
        print("-" * 60)
        return

    # Check 6: Check for mobile adblock/DNS warnings
    if public_url:
        print("[DIAGNOSTIC] REMOTE CLIENT ADVICE")
        print("  - Note: Trycloudflare and Ngrok endpoints are sometimes blocked by aggressive mobile DNS, adblockers, or corporate firewalls.")
        print("  - Tip: If you get a connection timeout on your mobile app but the web browser works, try switching off Wi-Fi on your phone to use cellular data.")
        print("=" * 60)
        return

    print("[SUCCESS] No active issues discovered in environment configurations. System reports ready.")
    print("=" * 60)
