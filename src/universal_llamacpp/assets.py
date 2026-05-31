import os
import glob
from dataclasses import dataclass
from typing import Optional, List

from .config import AssetConfig
from .downloader import download_file
from .utils import find_files_by_pattern

@dataclass
class AssetInfo:
    model_path: str
    mmproj_path: Optional[str] = None
    model_size_gb: float = 0.0
    mmproj_size_gb: float = 0.0


def get_file_size_gb(file_path: str) -> float:
    """Returns the size of the file in Gigabytes, rounded to two decimal places."""
    try:
        return round(os.path.getsize(file_path) / (1024 ** 3), 2)
    except Exception:
        return 0.0


def scan_for_models(directory: str, pattern: str = "*.gguf", exclude_substrings: List[str] = None) -> List[str]:
    """Scans the directory recursively for model files matching pattern, excluding substrings like mmproj."""
    if exclude_substrings is None:
        exclude_substrings = []
        
    all_files = find_files_by_pattern(directory, pattern)
    filtered = []
    for f in all_files:
        name_lower = os.path.basename(f).lower()
        if not any(sub.lower() in name_lower for sub in exclude_substrings):
            filtered.append(f)
    return filtered


def scan_for_mmproj(directory: str, pattern: str = "*mmproj*.gguf") -> List[str]:
    """Scans directory recursively for vision projector GGUFs containing mmproj in filename."""
    # Try custom search
    candidates = find_files_by_pattern(directory, pattern)
    if not candidates:
        # Fallback to search any GGUF with mmproj in filename
        candidates = find_files_by_pattern(directory, "*.gguf")
        candidates = [c for c in candidates if "mmproj" in os.path.basename(c).lower()]
    return candidates


def resolve_assets(config: AssetConfig) -> AssetInfo:
    """
    Resolves the main LLM model and optional multimodal projector assets based on AssetConfig.
    Manages downloads, directory scans, auto-prioritization, and file details.
    """
    config.validate()

    # Determine runtime working folders
    if os.path.exists("/kaggle/working"):
        download_dir = "/kaggle/working/models"
        search_roots = ["/kaggle/input", "/kaggle/working"]
    elif os.path.exists("/content"):
        download_dir = "/content/models"
        search_roots = ["/content", "/content/drive/MyDrive"]
    else:
        download_dir = os.path.abspath("./models")
        search_roots = [os.path.abspath(".")]

    os.makedirs(download_dir, exist_ok=True)

    resolved_model_path = ""
    resolved_mmproj_path = None

    # --- Part 1: Resolve Main LLM Model ---
    if config.model_source == "url":
        # Extract filename from URL safely
        filename = config.model_url.split("/")[-1].split("?")[0]
        if not filename.endswith(".gguf"):
            filename += ".gguf"
        model_dest = os.path.join(download_dir, filename)
        
        print(f"Resolving model GGUF from URL...")
        resolved_model_path = download_file(
            url=config.model_url,
            dest_path=model_dest,
            hf_token=config.hf_token,
            backend=config.backend,
            force_download=config.force_download
        )

    elif config.model_source == "kaggle_dataset":
        scan_root = "/kaggle/input"
        print(f"Scanning Kaggle attached datasets under {scan_root} for GGUF models...")
        candidates = scan_for_models(scan_root, config.model_name_pattern, exclude_substrings=["mmproj"])
        
        if not candidates:
            raise FileNotFoundError(
                f"No matching GGUF model files found recursively under {scan_root} (excluding 'mmproj'). "
                f"Please ensure you attached a dataset containing .gguf models."
            )
            
        # Select largest non-mmproj GGUF if multiple candidates exist
        candidates_by_size = sorted(candidates, key=os.path.getsize, reverse=True)
        print(f"Found {len(candidates)} model candidates. Selecting largest: {candidates_by_size[0]} ({get_file_size_gb(candidates_by_size[0])} GB)")
        resolved_model_path = candidates_by_size[0]

    elif config.model_source in {"drive_path", "local_path"}:
        path = os.path.abspath(config.model_path)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Configured model path does not exist: {path}")
            
        if os.path.isdir(path):
            print(f"Scanning directory {path} for models matching pattern {config.model_name_pattern}...")
            candidates = scan_for_models(path, config.model_name_pattern, exclude_substrings=["mmproj"])
            if not candidates:
                raise FileNotFoundError(f"No GGUF models found in directory {path} matching pattern {config.model_name_pattern}")
            candidates_by_size = sorted(candidates, key=os.path.getsize, reverse=True)
            resolved_model_path = candidates_by_size[0]
        else:
            resolved_model_path = path

    elif config.model_source == "auto_scan":
        print("Auto-scanning system directory for GGUF models...")
        candidates = []
        for root in search_roots:
            if os.path.exists(root):
                candidates.extend(scan_for_models(root, config.model_name_pattern, exclude_substrings=["mmproj"]))
        
        if not candidates:
            raise FileNotFoundError(
                f"Auto-scan found no model GGUF files matching pattern '{config.model_name_pattern}' "
                f"in search roots: {search_roots}."
            )
        
        candidates_by_size = sorted(candidates, key=os.path.getsize, reverse=True)
        print(f"Auto-scan found {len(candidates)} candidates. Selecting largest: {candidates_by_size[0]}")
        resolved_model_path = candidates_by_size[0]


    # --- Part 2: Resolve MMProj (Multimodal Projector) ---
    if config.mmproj_source == "none":
        resolved_mmproj_path = None
        print("Vision support disabled (mmproj_source='none')")
        
    elif config.mmproj_source == "url":
        filename = config.mmproj_url.split("/")[-1].split("?")[0]
        if not filename.endswith(".gguf"):
            filename += ".gguf"
        mmproj_dest = os.path.join(download_dir, filename)
        
        print(f"Resolving MMProj GGUF from URL...")
        resolved_mmproj_path = download_file(
            url=config.mmproj_url,
            dest_path=mmproj_dest,
            hf_token=config.hf_token,
            backend=config.backend,
            force_download=config.force_download
        )

    elif config.mmproj_source == "kaggle_dataset":
        scan_root = "/kaggle/input"
        print(f"Scanning Kaggle attached datasets under {scan_root} for MMProj GGUF files...")
        candidates = scan_for_mmproj(scan_root, config.mmproj_name_pattern)
        
        if not candidates:
            raise FileNotFoundError(f"No MMProj GGUF files found recursively under {scan_root} matching pattern '{config.mmproj_name_pattern}'")
            
        # Match rule: Prefer MMProj in the SAME directory as the selected model file
        model_dir = os.path.dirname(resolved_model_path)
        matching_siblings = [c for c in candidates if os.path.dirname(c) == model_dir]
        
        if matching_siblings:
            resolved_mmproj_path = matching_siblings[0]
            print(f"Found matching MMProj sibling in model folder: {resolved_mmproj_path}")
        else:
            resolved_mmproj_path = candidates[0]
            print(f"No MMProj sibling found. Selecting first candidate: {resolved_mmproj_path}")

    elif config.mmproj_source in {"drive_path", "local_path"}:
        path = os.path.abspath(config.mmproj_path)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Configured MMProj path does not exist: {path}")
            
        if os.path.isdir(path):
            print(f"Scanning directory {path} for MMProj files...")
            candidates = scan_for_mmproj(path, config.mmproj_name_pattern)
            if not candidates:
                raise FileNotFoundError(f"No MMProj files found in directory {path} matching pattern {config.mmproj_name_pattern}")
            resolved_mmproj_path = candidates[0]
        else:
            resolved_mmproj_path = path

    elif config.mmproj_source == "auto_scan":
        print("Auto-scanning system directory for MMProj GGUFs...")
        candidates = []
        for root in search_roots:
            if os.path.exists(root):
                candidates.extend(scan_for_mmproj(root, config.mmproj_name_pattern))
                
        if not candidates:
            # Warnings instead of raising to allow non-blocking failure if vision projector scan fails
            print(f"Warning: Auto-scan found no MMProj GGUF matching pattern '{config.mmproj_name_pattern}'. Setting mmproj to None.")
            resolved_mmproj_path = None
        else:
            # Try to match same directory
            model_dir = os.path.dirname(resolved_model_path)
            matching_siblings = [c for c in candidates if os.path.dirname(c) == model_dir]
            if matching_siblings:
                resolved_mmproj_path = matching_siblings[0]
            else:
                resolved_mmproj_path = candidates[0]
            print(f"Auto-scan resolved MMProj: {resolved_mmproj_path}")

    # Perform pairing warning
    if resolved_mmproj_path:
        model_name = os.path.basename(resolved_model_path).lower()
        mmproj_name = os.path.basename(resolved_mmproj_path).lower()
        
        # Check if they share typical families
        families = ["gemma", "llama", "qwen", "phi", "minicpm", "smolvlm"]
        model_fam = next((f for f in families if f in model_name), "")
        mmproj_fam = next((f for f in families if f in mmproj_name), "")
        
        if model_fam and mmproj_fam and model_fam != mmproj_fam:
            print(
                f"\n[WARNING] Mismatched Model & Projector Pairing Risk:\n"
                f"  Model appears to be: {model_fam.upper()}\n"
                f"  Projector appears to be: {mmproj_fam.upper()}\n"
                f"  Combining mismatched families may lead to server crashes or corrupted vision inference!\n"
            )

    return AssetInfo(
        model_path=resolved_model_path,
        mmproj_path=resolved_mmproj_path,
        model_size_gb=get_file_size_gb(resolved_model_path),
        mmproj_size_gb=get_file_size_gb(resolved_mmproj_path) if resolved_mmproj_path else 0.0
    )
