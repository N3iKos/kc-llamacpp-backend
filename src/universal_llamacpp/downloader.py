import os
import shutil
import subprocess
import requests
from typing import Dict, Any
from tqdm import tqdm

def ensure_aria2c() -> bool:
    """
    Attempts to locate the `aria2c` binary. If missing, attempts to install it
    using the system package manager (apt-get). Returns True if available, False otherwise.
    """
    if shutil.which("aria2c"):
        return True

    # Check if we are running in an environment with apt-get (typical Colab/Kaggle base images)
    try:
        # Check if apt-get is available
        subprocess.run(["apt-get", "--version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print("aria2c not found. Attempting installation via apt-get...")
        
        # Run updates and installation
        subprocess.run(["apt-get", "update", "-y"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        res = subprocess.run(["apt-get", "install", "-y", "aria2"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        
        if res.returncode == 0 and shutil.which("aria2c"):
            print("aria2c successfully installed on system.")
            return True
    except Exception:
        pass

    print("aria2c not available or install failed. Falling back to Python requests + tqdm downloader.")
    return False


def download_file(
    url: str,
    dest_path: str,
    hf_token: str = "",
    backend: str = "aria2",
    force_download: bool = False
) -> str:
    """
    Downloads a file from url to dest_path. Handles directory creation, Hugging Face headers,
    forced redownload, and supports aria2 or requests fallback.
    
    Returns the absolute path of the downloaded file.
    """
    dest_path = os.path.abspath(dest_path)
    parent_dir = os.path.dirname(dest_path)
    os.makedirs(parent_dir, exist_ok=True)

    if os.path.exists(dest_path) and not force_download:
        print(f"File already exists: {dest_path} (Skipping download, force_download=False)")
        return dest_path

    # Clean up incomplete files if forcing redownload
    if os.path.exists(dest_path) and force_download:
        os.remove(dest_path)

    # Determine backend
    use_aria2 = (backend.lower() == "aria2") and ensure_aria2c()

    if use_aria2:
        try:
            print(f"Downloading with aria2c: {url} -> {dest_path}")
            
            # Prepare arguments for aria2c
            cmd = [
                "aria2c",
                "--console-log-level=error",
                "--summary-interval=5",
                "--max-connection-per-server=16",
                "--min-split-size=4M",
                "--split=16",
                "--continue=true",
                "-o", os.path.basename(dest_path),
                "-d", os.path.dirname(dest_path),
                url
            ]

            # Append Hugging Face Auth headers if provided
            # Note: For Hugging Face URLs we add custom headers
            if hf_token:
                cmd.insert(1, f"--header=Authorization: Bearer {hf_token}")

            # Execute download
            # Run and stream the output line by line to keep user informed without filling buffer
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1
            )
            
            # Print periodically or stream summary lines
            while True:
                line = process.stdout.readline()
                if not line:
                    break
                # Only print lines containing useful info like progress percent/speed
                if "%" in line or "MiB" in line or "GiB" in line or "ETA" in line:
                    print(f"  [aria2c] {line.strip()}", end="\r", flush=True)

            process.wait()
            print() # Clear line from carriage return

            if process.returncode == 0 and os.path.exists(dest_path):
                print(f"Successfully downloaded: {dest_path}")
                return dest_path
            else:
                print(f"aria2c returned code {process.returncode}. Attempting requests fallback...")
        except Exception as e:
            print(f"aria2c failed due to exception: {e}. Falling back to requests...")

    # Fallback to requests + tqdm
    print(f"Downloading with requests: {url} -> {dest_path}")
    headers = {}
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"

    # Standard headers for browser mimicking
    headers["User-Agent"] = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"

    # Allow redirects
    response = requests.get(url, headers=headers, stream=True, allow_redirects=True)
    
    # Catch authentication/http errors
    if response.status_code == 401 or response.status_code == 403:
        raise PermissionError(
            f"Authentication failed (HTTP {response.status_code}). "
            f"Please verify your HF_TOKEN / authentication headers."
        )
    response.raise_for_status()

    total_size = int(response.headers.get("content-length", 0))
    block_size = 1024 * 1024  # 1MB blocks

    with open(dest_path, "wb") as f, tqdm(
        total=total_size,
        unit="iB",
        unit_scale=True,
        desc=os.path.basename(dest_path),
        leave=True
    ) as bar:
        for chunk in response.iter_content(chunk_size=block_size):
            if chunk:
                bytes_written = f.write(chunk)
                bar.update(bytes_written)

    if os.path.exists(dest_path):
        print(f"Successfully downloaded: {dest_path}")
        return dest_path
    else:
        raise FileNotFoundError(f"Download completed but destination file does not exist: {dest_path}")
