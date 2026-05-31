import warnings
from dataclasses import dataclass, field, asdict
from typing import Union, Optional, Dict, Any

@dataclass
class PrebuiltConfig:
    source: str = "auto"  # "auto", "custom_url", "kaggle_dataset", "drive_path", "local_path"
    url: str = ""
    path: str = ""
    cuda_version: str = "12.8"
    repo: str = "ai-dock/llama.cpp-cuda"
    force_download: bool = False

    def validate(self) -> None:
        valid_sources = {"auto", "custom_url", "kaggle_dataset", "drive_path", "local_path"}
        if self.source not in valid_sources:
            raise ValueError(f"PrebuiltConfig source must be one of {valid_sources}, got '{self.source}'")
        
        if self.source == "custom_url" and not self.url:
            raise ValueError("PrebuiltConfig url must be specified when source is 'custom_url'")
        
        if self.source in {"drive_path", "local_path"} and not self.path:
            raise ValueError(f"PrebuiltConfig path must be specified when source is '{self.source}'")


@dataclass
class AssetConfig:
    model_source: str = "url"          # "url", "kaggle_dataset", "drive_path", "local_path", "auto_scan"
    model_url: str = ""
    model_path: str = ""
    model_name_pattern: str = "*.gguf"

    mmproj_source: str = "none"        # "none", "url", "kaggle_dataset", "drive_path", "local_path", "auto_scan"
    mmproj_url: str = ""
    mmproj_path: str = ""
    mmproj_name_pattern: str = "*mmproj*.gguf"

    hf_token: str = ""
    hf_token_secret_label: str = ""
    backend: str = "aria2"             # "aria2", "requests"
    force_download: bool = False

    def validate(self) -> None:
        valid_model_sources = {"url", "kaggle_dataset", "drive_path", "local_path", "auto_scan"}
        valid_mmproj_sources = {"none", "url", "kaggle_dataset", "drive_path", "local_path", "auto_scan"}

        if self.model_source not in valid_model_sources:
            raise ValueError(f"AssetConfig model_source must be one of {valid_model_sources}, got '{self.model_source}'")
        if self.mmproj_source not in valid_mmproj_sources:
            raise ValueError(f"AssetConfig mmproj_source must be one of {valid_mmproj_sources}, got '{self.mmproj_source}'")

        if self.model_source == "url" and not self.model_url:
            raise ValueError("AssetConfig model_url must be provided when model_source is 'url'")
        if self.model_source in {"drive_path", "local_path"} and not self.model_path:
            raise ValueError(f"AssetConfig model_path must be provided when model_source is '{self.model_source}'")

        if self.mmproj_source == "url" and not self.mmproj_url:
            raise ValueError("AssetConfig mmproj_url must be provided when mmproj_source is 'url'")
        if self.mmproj_source in {"drive_path", "local_path"} and not self.mmproj_path:
            raise ValueError(f"AssetConfig mmproj_path must be provided when mmproj_source is '{self.mmproj_source}'")


@dataclass
class ServerConfig:
    model_alias: str = "local"
    host: str = "0.0.0.0"
    port: int = 8080

    ctx_size: int = 8192
    batch_size: int = 256
    ubatch_size: int = 64

    gpu_layers: int = 999
    split_mode: str = "layer"           # "layer", "row", "none"
    tensor_split: Optional[str] = "1,1"
    cuda_visible_devices: Optional[str] = "0,1"

    threads: int = 4
    parallel: int = 1

    reasoning_format: str = "none"      # "none", "deepseek", "auto"
    enable_thinking: bool = False

    enable_vision: Union[str, bool] = "auto"  # "auto", True, False
    mmproj_offload: bool = False
    image_min_tokens: Optional[int] = None
    image_max_tokens: Optional[int] = None

    cont_batching: bool = True
    metrics: bool = True
    verbose: bool = True
    no_warmup: bool = False

    api_key: str = ""

    def validate(self) -> None:
        if self.port < 1 or self.port > 65535:
            raise ValueError(f"ServerConfig port must be in range 1-65535, got {self.port}")
        
        if self.batch_size < self.ubatch_size:
            warnings.warn(
                f"batch_size ({self.batch_size}) is less than ubatch_size ({self.ubatch_size}). "
                f"Aligning batch_size to match ubatch_size ({self.ubatch_size}) to prevent server crashes.",
                UserWarning
            )
            # Self-correcting
            self.batch_size = self.ubatch_size

        if self.ctx_size <= 0:
            raise ValueError("ServerConfig ctx_size must be a positive integer.")

        valid_split_modes = {"layer", "row", "none"}
        if self.split_mode not in valid_split_modes:
            raise ValueError(f"ServerConfig split_mode must be one of {valid_split_modes}, got '{self.split_mode}'")

        valid_reasoning_formats = {"none", "deepseek", "auto"}
        if self.reasoning_format not in valid_reasoning_formats:
            raise ValueError(f"ServerConfig reasoning_format must be one of {valid_reasoning_formats}, got '{self.reasoning_format}'")

        if isinstance(self.enable_vision, str):
            val_lower = self.enable_vision.lower()
            if val_lower == "true":
                self.enable_vision = True
            elif val_lower == "false":
                self.enable_vision = False
            elif val_lower == "auto":
                self.enable_vision = "auto"
            else:
                raise ValueError(f"ServerConfig enable_vision must be True, False, or 'auto', got '{self.enable_vision}'")


@dataclass
class TunnelConfig:
    provider: str = "cloudflare"       # "cloudflare", "ngrok", "none"
    port: int = 8080

    ngrok_authtoken: str = ""
    ngrok_secret_label: str = "ngrok"

    cloudflare_mode: str = "quick"      # "quick", "named_later"
    cloudflared_path: str = ""

    def validate(self) -> None:
        valid_providers = {"cloudflare", "ngrok", "none"}
        if self.provider not in valid_providers:
            raise ValueError(f"TunnelConfig provider must be one of {valid_providers}, got '{self.provider}'")
        
        if self.provider == "ngrok" and not self.ngrok_authtoken and not self.ngrok_secret_label:
            warnings.warn("TunnelConfig provider is set to 'ngrok', but no authtoken or secret label is configured.", UserWarning)


def to_dict(config_obj: Any) -> Dict[str, Any]:
    """Helper utility to convert any configuration dataclass into a python dictionary."""
    return asdict(config_obj)
