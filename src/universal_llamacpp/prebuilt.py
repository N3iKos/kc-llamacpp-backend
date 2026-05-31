import os
import requests
import subprocess
import shutil
from dataclasses import dataclass
from typing import List, Dict, Any, Optional

from .config import PrebuiltConfig
from .downloader import download_file
from .utils import extract_archive, find_files_by_pattern, make_executable, run_command_silent

@dataclass
class PrebuiltInfo:
    llama_server_path: str
    llama_cli_path: str
    library_path: str = ""
    version_info: str = ""
    devices_info: str = ""

def query_latest_release(repo: str, cuda_version: str = "12.8") -> str:
    """
    Queries GitHub API to find the latest release browser download URL
    matching the target CUDA version. Falls back to a structured URL if rate-limited.
    """
    url = f"https://api.github.com/repos/{repo}/releases/latest"
    fallback_tag = "latest"
    fallback_url = f"https://github.com/ai-dock/llama.cpp-cuda/releases/download/{fallback_tag}/llama.cpp-cuda-12.8.tar.gz"

    try:
        response = requests.get(url, timeout=5)
        if response.status_code == 200:
            data = response.json()
            assets = data.get("assets", [])
            
            # Formats to look for: "cuda-12.8", "cuda12.8", "cuda128"
            patterns = [
                f"cuda-{cuda_version}",
                f"cuda{cuda_version.replace('.', '')}",
                f"cuda-{cuda_version.split('.')[0]}"
            ]
            
            for asset in assets:
                name = asset.get("name", "").lower()
                if any(p in name for p in patterns) and name.endswith((".tar.gz", ".zip")):
                    download_url = asset.get("browser_download_url")
                    if download_url:
                        print(f"Found compatible release asset matching CUDA {cuda_version}: {asset.get('name')}")
                        return download_url
            
            # If no exact cuda match, fallback to first archive asset
            for asset in assets:
                name = asset.get("name", "").lower()
                if name.endswith((".tar.gz", ".zip")):
                    download_url = asset.get("browser_download_url")
                    if download_url:
                        print(f"No exact CUDA version match. Using first available archive: {asset.get('name')}")
                        return download_url
    except Exception as e:
        print(f"Warning: Failed to query GitHub API for {repo}: {e}. Utilizing fallback URL.")

    return fallback_url


def verify_binary(binary_path: str, library_path: str = "") -> tuple[str, str]:
    """
    Verifies the prebuilt binary by running it with --version and --list-devices.
    Returns a tuple of (version_info, devices_info).
    """
    make_executable(binary_path)
    
    # Configure shared libraries environment (critical to prevent .so loading errors)
    env = os.environ.copy()
    if library_path:
        old_ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{library_path}:{old_ld}" if old_ld else library_path

    version_str = "Unknown version"
    devices_str = "Unknown devices"

    # Test version
    try:
        res = subprocess.run(
            [binary_path, "--version"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
            timeout=5
        )
        if res.returncode == 0 or res.stdout or res.stderr:
            version_str = (res.stdout + res.stderr).strip().split("\n")[0]
    except Exception as e:
        version_str = f"Error executing binary: {e}"

    # Test device listing
    try:
        res = subprocess.run(
            [binary_path, "--list-devices"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
            timeout=5
        )
        if res.returncode == 0 or res.stdout or res.stderr:
            devices_str = (res.stdout + res.stderr).strip()
    except Exception:
        devices_str = "No devices reported or --list-devices not supported by binary."

    return version_str, devices_str


def ensure_prebuilt(config: PrebuiltConfig) -> PrebuiltInfo:
    """
    Resolves the llama.cpp server and CLI binaries based on PrebuiltConfig.
    Downloads, extracts, scans directories, sets permissions, and verifies binaries.
    """
    config.validate()
    
    # Determine base working directory for downloads/extractions
    if os.path.exists("/kaggle/working"):
        base_dir = "/kaggle/working/prebuilt"
    elif os.path.exists("/content"):
        base_dir = "/content/prebuilt"
    else:
        base_dir = os.path.abspath("./prebuilt")
        
    os.makedirs(base_dir, exist_ok=True)
    
    archive_path = ""
    extracted_dir = ""

    # Source Resolution
    if config.source == "auto":
        download_url = query_latest_release(config.repo, config.cuda_version)
        ext = ".tar.gz" if "tar.gz" in download_url else ".zip"
        archive_path = os.path.join(base_dir, f"prebuilt_auto{ext}")
        download_file(download_url, archive_path, force_download=config.force_download)
        extracted_dir = os.path.join(base_dir, "extracted_auto")
        extract_archive(archive_path, extracted_dir)

    elif config.source == "custom_url":
        ext = ".tar.gz" if "tar.gz" in config.url else ".zip"
        archive_path = os.path.join(base_dir, f"prebuilt_custom{ext}")
        download_file(config.url, archive_path, force_download=config.force_download)
        extracted_dir = os.path.join(base_dir, "extracted_custom")
        extract_archive(archive_path, extracted_dir)

    elif config.source == "kaggle_dataset":
        scan_dir = "/kaggle/input"
        print(f"Scanning Kaggle dataset directory for precompiled llama-server binaries under: {scan_dir}")
        candidates = find_files_by_pattern(scan_dir, "llama-server")
        if not candidates:
            raise FileNotFoundError(
                f"No 'llama-server' binary found recursively under {scan_dir}. "
                "Please verify that your Kaggle dataset contains the precompiled llama.cpp binary folder."
            )
        # Select closest depth or first candidate
        print(f"Found {len(candidates)} prebuilt candidates. Selecting best candidate: {candidates[0]}")
        server_path = candidates[0]
        # Infert sibling llama-cli
        cli_sibling = os.path.join(os.path.dirname(server_path), "llama-cli")
        cli_path = cli_sibling if os.path.exists(cli_sibling) else server_path
        lib_dir = os.path.dirname(server_path)
        
        make_executable(server_path)
        make_executable(cli_path)
        v, d = verify_binary(server_path, lib_dir)
        return PrebuiltInfo(
            llama_server_path=server_path,
            llama_cli_path=cli_path,
            library_path=lib_dir,
            version_info=v,
            devices_info=d
        )

    elif config.source in {"drive_path", "local_path"}:
        path = os.path.abspath(config.path)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Configured prebuilt path does not exist: {path}")
            
        if os.path.isdir(path):
            print(f"Scanning directory {path} for llama-server binaries...")
            candidates = find_files_by_pattern(path, "llama-server")
            if not candidates:
                raise FileNotFoundError(f"No 'llama-server' binary found in directory: {path}")
            server_path = candidates[0]
        else:
            server_path = path

        cli_sibling = os.path.join(os.path.dirname(server_path), "llama-cli")
        cli_path = cli_sibling if os.path.exists(cli_sibling) else server_path
        lib_dir = os.path.dirname(server_path)
        
        make_executable(server_path)
        make_executable(cli_path)
        v, d = verify_binary(server_path, lib_dir)
        return PrebuiltInfo(
            llama_server_path=server_path,
            llama_cli_path=cli_path,
            library_path=lib_dir,
            version_info=v,
            devices_info=d
        )

    # For extracted archives
    if extracted_dir:
        print(f"Scanning extracted folders under {extracted_dir} for binaries...")
        servers = find_files_by_pattern(extracted_dir, "llama-server")
        if not servers:
            # Maybe the executable matches on windows name
            servers = find_files_by_pattern(extracted_dir, "llama-server.exe")
            if not servers:
                # Fallback scan for any file containing llama-server
                servers = find_files_by_pattern(extracted_dir, "*llama-server*")
                if not servers:
                    raise FileNotFoundError(f"Could not locate 'llama-server' binary within the extracted prebuilt files in {extracted_dir}")
        
        server_path = servers[0]
        cli_pattern = "llama-cli.exe" if server_path.endswith(".exe") else "llama-cli"
        clis = find_files_by_pattern(extracted_dir, cli_pattern)
        cli_path = clis[0] if clis else server_path
        
        lib_dir = os.path.dirname(server_path)
        make_executable(server_path)
        make_executable(cli_path)
        v, d = verify_binary(server_path, lib_dir)
        
        return PrebuiltInfo(
            llama_server_path=server_path,
            llama_cli_path=cli_path,
            library_path=lib_dir,
            version_info=v,
            devices_info=d
        )

    raise ValueError("Invalid configuration or state reached in Prebuilt resolver.")
