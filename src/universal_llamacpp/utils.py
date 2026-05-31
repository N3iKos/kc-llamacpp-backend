import os
import tarfile
import zipfile
import stat
import subprocess
from typing import List

def extract_archive(archive_path: str, extract_to: str) -> str:
    """
    Extracts a .tar.gz, .tgz, or .zip archive to the extract_to directory.
    Returns the absolute path of the directory.
    """
    archive_path = os.path.abspath(archive_path)
    extract_to = os.path.abspath(extract_to)
    os.makedirs(extract_to, exist_ok=True)

    print(f"Extracting archive: {archive_path} -> {extract_to}")
    
    if archive_path.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zip_ref:
            zip_ref.extractall(extract_to)
    elif archive_path.endswith((".tar.gz", ".tgz")):
        with tarfile.open(archive_path, "r:gz") as tar_ref:
            tar_ref.extractall(extract_to)
    elif archive_path.endswith(".tar"):
        with tarfile.open(archive_path, "r") as tar_ref:
            tar_ref.extractall(extract_to)
    else:
        raise ValueError(f"Unsupported archive format: {archive_path}")

    print("Extraction completed successfully.")
    return extract_to


def find_files_by_pattern(directory: str, pattern: str) -> List[str]:
    """
    Recursively scans the directory for files matching the given shell-style pattern (e.g. *.gguf).
    Returns a sorted list of absolute file paths.
    """
    import fnmatch
    matches = []
    for root, dirnames, filenames in os.walk(directory):
        for filename in fnmatch.filter(filenames, pattern):
            matches.append(os.path.abspath(os.path.join(root, filename)))
    return sorted(matches)


def make_executable(file_path: str) -> None:
    """
    Adjusts file permissions to make the target executable (chmod +x) on Unix systems.
    Does nothing on Windows.
    """
    if os.name == "nt":
        return # Executable permissions do not apply in the same way on Windows
        
    try:
        st = os.stat(file_path)
        os.chmod(file_path, st.st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
    except Exception as e:
        print(f"Warning: Failed to set executable permissions on {file_path}: {e}")


def run_command_silent(cmd: List[str]) -> subprocess.CompletedProcess:
    """Runs a shell command and returns the CompletedProcess object. Silences standard outputs."""
    return subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=10
    )
