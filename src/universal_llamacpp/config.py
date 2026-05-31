from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

@dataclass
class RuntimePaths:
    root: Path = Path('/kaggle/working')
    downloads_dir: Path = Path('/kaggle/working/downloads')
    prebuilt_dir: Path = Path('/kaggle/working/llama.cpp-cuda')
    model_dir: Path = Path('/kaggle/working/models')
    mmproj_dir: Path = Path('/kaggle/working/mmproj')
    logs_dir: Path = Path('/kaggle/working')
    cloudflared_dir: Path = Path('/kaggle/working/cloudflared')
    ngrok_dir: Path = Path('/kaggle/working/ngrok')
    @classmethod
    def for_root(cls, root: str | Path) -> 'RuntimePaths':
        r=Path(root); return cls(r,r/'downloads',r/'llama.cpp-cuda',r/'models',r/'mmproj',r,r/'cloudflared',r/'ngrok')
    def mkdirs(self):
        for p in [self.root,self.downloads_dir,self.prebuilt_dir,self.model_dir,self.mmproj_dir,self.logs_dir,self.cloudflared_dir,self.ngrok_dir]: p.mkdir(parents=True, exist_ok=True)

@dataclass
class PrebuiltConfig:
    source: Literal['auto','custom_url','kaggle_dataset','drive_path','local_path']='auto'
    url: str=''; path: str=''; cuda_version: str='12.8'; repo: str='ai-dock/llama.cpp-cuda'; force_download: bool=False
@dataclass
class PrebuiltInfo:
    llama_server_path: Path; llama_cli_path: Path | None; llama_home: Path; env: dict[str,str]
@dataclass
class AssetConfig:
    model_source: Literal['url','kaggle_dataset','drive_path','local_path','auto_scan']='url'
    model_url: str=''; model_path: str=''; model_name_pattern: str='*.gguf'
    mmproj_source: Literal['none','url','kaggle_dataset','drive_path','local_path','auto_scan']='none'
    mmproj_url: str=''; mmproj_path: str=''; mmproj_name_pattern: str='*mmproj*.gguf'
    hf_token: str=''; hf_token_secret_label: str=''; backend: Literal['aria2','requests']='aria2'; force_download: bool=False
@dataclass
class AssetInfo:
    model_path: Path; mmproj_path: Path | None=None
@dataclass
class ServerConfig:
    model_alias: str='local'; host: str='0.0.0.0'; port: int=8080
    ctx_size: int=8192; batch_size: int=256; ubatch_size: int=64
    gpu_layers: int=999; split_mode: str='layer'; tensor_split: str='1,1'; cuda_visible_devices: str='0,1'
    threads: int=4; parallel: int=1
    reasoning_format: str='none'; enable_thinking: bool=False
    enable_vision: str | bool='auto'; mmproj_offload: bool=False; image_min_tokens: int | None=None; image_max_tokens: int | None=None
    cont_batching: bool=True; metrics: bool=True; verbose: bool=True; no_warmup: bool=False; api_key: str=''
@dataclass
class ServerInfo:
    pid: int; local_base_url: str; model_alias: str; command: list[str]; log_path: Path; pid_path: Path
@dataclass
class TunnelConfig:
    provider: Literal['cloudflare','ngrok','none']='cloudflare'; port: int=8080
    ngrok_authtoken: str=''; ngrok_secret_label: str='ngrok'; cloudflare_mode: str='quick'; cloudflared_path: str=''
@dataclass
class TunnelInfo:
    provider: str; public_url: str; public_base_url: str; pid: int | None=None; log_path: Path | None=None
