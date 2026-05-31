import os
import re
import sys
import time
import subprocess
import requests
import json
from dataclasses import dataclass
from typing import Optional, Dict, Any

from .config import TunnelConfig
from .platform import detect_platform
from .utils import make_executable, extract_archive
from .downloader import download_file
from .server import read_runtime_state, write_runtime_state

@dataclass
class TunnelInfo:
    provider: str
    public_url: str
    pid: int
    log_file: str

CF_LOG = "cloudflared.log"
NGROK_LOG = "ngrok.log"

def get_cf_log_path() -> str:
    """Gets absolute path of cloudflared.log based on environment."""
    if os.path.exists("/kaggle/working"):
        return os.path.join("/kaggle/working", CF_LOG)
    elif os.path.exists("/content"):
        return os.path.join("/content", CF_LOG)
    return os.path.abspath(CF_LOG)


def get_ngrok_log_path() -> str:
    """Gets absolute path of ngrok.log based on environment."""
    if os.path.exists("/kaggle/working"):
        return os.path.join("/kaggle/working", NGROK_LOG)
    elif os.path.exists("/content"):
        return os.path.join("/content", NGROK_LOG)
    return os.path.abspath(NGROK_LOG)


def ensure_cloudflared() -> str:
    """
    Downloads and caches the official static binary for cloudflared based on operating system.
    Returns the absolute path of the cloudflared executable.
    """
    plat = detect_platform()
    
    if os.path.exists("/kaggle/working"):
        bin_dir = "/kaggle/working/bin"
    elif os.path.exists("/content"):
        bin_dir = "/content/bin"
    else:
        bin_dir = os.path.abspath("./bin")
        
    os.makedirs(bin_dir, exist_ok=True)
    
    if plat.os_name == "windows":
        cf_bin = os.path.join(bin_dir, "cloudflared.exe")
        url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-windows-amd64.exe"
    else:
        cf_bin = os.path.join(bin_dir, "cloudflared")
        url = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"

    if os.path.exists(cf_bin):
        make_executable(cf_bin)
        return cf_bin

    print(f"Downloading cloudflared binary for platform: {plat.os_name.upper()}...")
    download_file(url, cf_bin, force_download=False)
    make_executable(cf_bin)
    return cf_bin


def ensure_ngrok() -> str:
    """
    Downloads and caches the official static binary for ngrok based on operating system.
    Returns the absolute path of the ngrok executable.
    """
    plat = detect_platform()
    
    if os.path.exists("/kaggle/working"):
        bin_dir = "/kaggle/working/bin"
    elif os.path.exists("/content"):
        bin_dir = "/content/bin"
    else:
        bin_dir = os.path.abspath("./bin")
        
    os.makedirs(bin_dir, exist_ok=True)
    
    if plat.os_name == "windows":
        ngrok_bin = os.path.join(bin_dir, "ngrok.exe")
        url = "https://bin.equinox.io/c/bPf3BbqSpns/ngrok-v3-stable-windows-amd64.zip"
        archive = os.path.join(bin_dir, "ngrok.zip")
    else:
        ngrok_bin = os.path.join(bin_dir, "ngrok")
        url = "https://bin.equinox.io/c/bPf3BbqSpns/ngrok-v3-stable-linux-amd64.tgz"
        archive = os.path.join(bin_dir, "ngrok.tar.gz")

    if os.path.exists(ngrok_bin):
        make_executable(ngrok_bin)
        return ngrok_bin

    print(f"Downloading ngrok binary package for platform: {plat.os_name.upper()}...")
    download_file(url, archive, force_download=False)
    extract_archive(archive, bin_dir)
    make_executable(ngrok_bin)
    
    # Cleanup archive
    try:
        os.remove(archive)
    except Exception:
        pass
        
    return ngrok_bin


def start_cloudflare_tunnel(port: int) -> TunnelInfo:
    """Starts a Cloudflare Quick Tunnel in the background and parses the generated public URL."""
    cf_bin = ensure_cloudflared()
    log_path = get_cf_log_path()
    
    # Clean old log
    if os.path.exists(log_path):
        os.remove(log_path)
        
    log_file_handle = open(log_path, "w")

    cmd = [cf_bin, "tunnel", "--url", f"http://127.0.0.1:{port}"]
    print(f"Launching Cloudflare Tunnel...")
    
    process = subprocess.Popen(
        cmd,
        stdout=log_file_handle,
        stderr=subprocess.STDOUT,
        text=True,
        close_fds=True
    )

    # Poll log file for public URL
    print("Waiting for Cloudflare Quick Tunnel URL...")
    public_url = ""
    start_time = time.time()
    
    # Regular expression to extract the trycloudflare URL
    cf_url_pattern = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")
    
    while time.time() - start_time < 30:
        if os.path.exists(log_path):
            with open(log_path, "r") as f:
                content = f.read()
                match = cf_url_pattern.search(content)
                if match:
                    public_url = match.group(0)
                    break
        time.sleep(1)

    if not public_url:
        process.terminate()
        log_file_handle.close()
        raise TimeoutError("Cloudflare Tunnel did not generate a public URL. Please inspect cloudflared.log.")

    # Save to runtime state
    state = read_runtime_state()
    state["tunnel_pid"] = process.pid
    state["tunnel_provider"] = "cloudflare"
    state["public_url"] = public_url
    write_runtime_state(state)

    print(f"Cloudflare Tunnel Active: {public_url}")
    return TunnelInfo(
        provider="cloudflare",
        public_url=public_url,
        pid=process.pid,
        log_file=log_path
    )


def start_ngrok_tunnel(port: int, authtoken: str) -> TunnelInfo:
    """Configures authentication and starts an Ngrok HTTP Tunnel in the background."""
    if not authtoken:
        raise ValueError("Ngrok authtoken is required to launch an Ngrok tunnel.")
        
    ngrok_bin = ensure_ngrok()
    log_path = get_ngrok_log_path()
    
    # 1. Add Authtoken config
    print("Adding Ngrok authtoken...")
    subprocess.run([ngrok_bin, "config", "add-authtoken", authtoken], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # Clean old log
    if os.path.exists(log_path):
        os.remove(log_path)
        
    log_file_handle = open(log_path, "w")

    # 2. Start Ngrok background process
    cmd = [ngrok_bin, "http", str(port)]
    print("Launching Ngrok Tunnel...")
    
    process = subprocess.Popen(
        cmd,
        stdout=log_file_handle,
        stderr=subprocess.STDOUT,
        text=True,
        close_fds=True
    )

    # 3. Poll Ngrok's local API (http://127.0.0.1:4040/api/tunnels) to fetch the public URL
    print("Querying Ngrok agent for public URL...")
    public_url = ""
    start_time = time.time()
    
    while time.time() - start_time < 30:
        try:
            res = requests.get("http://127.0.0.1:4040/api/tunnels", timeout=2)
            if res.status_code == 200:
                data = res.json()
                tunnels = data.get("tunnels", [])
                if tunnels:
                    # Capture the HTTPS endpoint if available
                    for t in tunnels:
                        url = t.get("public_url", "")
                        if url.startswith("https://"):
                            public_url = url
                            break
                    if not public_url:
                        public_url = tunnels[0].get("public_url", "")
                    break
        except requests.RequestException:
            pass
        time.sleep(1)

    if not public_url:
        process.terminate()
        log_file_handle.close()
        raise TimeoutError(
            "Ngrok did not report a public tunnel URL. "
            "Please verify that your authtoken is valid and your account isn't rate-limited."
        )

    # Save to runtime state
    state = read_runtime_state()
    state["tunnel_pid"] = process.pid
    state["tunnel_provider"] = "ngrok"
    state["public_url"] = public_url
    write_runtime_state(state)

    print(f"Ngrok Tunnel Active: {public_url}")
    return TunnelInfo(
        provider="ngrok",
        public_url=public_url,
        pid=process.pid,
        log_file=log_path
    )


def start_tunnel(config: TunnelConfig) -> Optional[TunnelInfo]:
    """
    Main entrypoint to spawn background tunnels based on TunnelConfig.
    Saves tunnel process metadata to system state and prints connection summaries.
    """
    config.validate()
    
    # Stop any existing tunnels first
    stop_tunnels()

    if config.provider == "none":
        print("Tunnels disabled (provider='none')")
        return None
        
    elif config.provider == "cloudflare":
        info = start_cloudflare_tunnel(config.port)
    
    elif config.provider == "ngrok":
        # Check for token in config, environment, or Kaggle Secrets
        token = config.ngrok_authtoken
        
        # Fallback to check Kaggle Secret / Environment
        if not token:
            token = os.environ.get("NGROK_AUTHTOKEN", "")
            
        if not token and config.ngrok_secret_label:
            # Attempt to read from Kaggle Secret client
            try:
                from kaggle_secrets import UserSecretsClient
                token = UserSecretsClient().get_secret(config.ngrok_secret_label)
                print(f"Successfully loaded Ngrok authtoken from Kaggle Secret: '{config.ngrok_secret_label}'")
            except Exception:
                pass
                
        # Fallback to check Colab standard user secrets if available
        if not token:
            try:
                from google.colab import userdata
                token = userdata.get(config.ngrok_secret_label)
                print(f"Successfully loaded Ngrok authtoken from Colab Secret: '{config.ngrok_secret_label}'")
            except Exception:
                pass

        if not token:
            raise ValueError(
                f"Ngrok provider requested but authtoken is empty! "
                f"Please pass NGROK_AUTHTOKEN or configure secret label: '{config.ngrok_secret_label}'"
            )
            
        info = start_ngrok_tunnel(config.port, token)
        
    else:
        raise ValueError(f"Unsupported tunnel provider: {config.provider}")

    # Print connection summary
    print("\n" + "="*50)
    print("STATUS: READY\n")
    print(f"Local Server Base URL:  http://127.0.0.1:{config.port}/v1")
    print(f"Public Server Base URL: {info.public_url}/v1")
    print(f"Model ID / Alias:       {read_runtime_state().get('model_alias', 'local')}")
    print(f"Completion Endpoint:    {info.public_url}/v1/chat/completions")
    print(f"Model Directory List:   {info.public_url}/v1/models")
    print("="*50 + "\n")
    
    return info


def stop_tunnels() -> None:
    """Terminates any active cloudflared or ngrok background tunnel processes."""
    state = read_runtime_state()
    pid = state.get("tunnel_pid")
    
    import psutil
    
    if pid and psutil.pid_exists(pid):
        print(f"Stopping background tunnel process (PID: {pid})...")
        try:
            p = psutil.Process(pid)
            p.terminate()
            p.wait(timeout=5)
        except Exception:
            try:
                p.kill()
            except Exception:
                pass

    # Safety sweeps
    for proc in psutil.process_iter(["pid", "name"]):
        try:
            name = proc.info["name"] or ""
            if "cloudflared" in name or "ngrok" in name:
                print(f"Terminating orphan tunnel process: {name} (PID: {proc.info['pid']})")
                proc.kill()
        except Exception:
            pass

    # Clear state entries
    state["tunnel_pid"] = None
    state["tunnel_provider"] = "none"
    state["public_url"] = ""
    write_runtime_state(state)
