from __future__ import annotations
from pathlib import Path
from .config import AssetConfig, AssetInfo, RuntimePaths
from .downloader import download_file, filename_from_url
from .platform import detect_platform
from .utils import file_size_gib, get_secret_or_env, scan_files, write_state

def _token(c: AssetConfig) -> str:
    if c.hf_token: return c.hf_token
    if c.hf_token_secret_label: return get_secret_or_env(c.hf_token_secret_label)
    return ''

def _bases(src: str):
    p=detect_platform()
    if src=='kaggle_dataset': return [Path('/kaggle/input')]
    if src=='drive_path': return [Path('/content/drive/MyDrive')]
    return p.input_dirs

def _model_candidates(bases, pattern): return [p for p in scan_files(bases, pattern) if p.suffix.lower()=='.gguf' and 'mmproj' not in p.name.lower()]
def _mmproj_candidates(bases, pattern): return [p for p in scan_files(bases, pattern) if p.suffix.lower()=='.gguf' and 'mmproj' in p.name.lower()]
def _largest(c):
    if not c: raise FileNotFoundError('Tidak ada kandidat GGUF.')
    return sorted(c, key=lambda p:p.stat().st_size, reverse=True)[0]
def _pick_mm(c, model=None):
    if not c: raise FileNotFoundError('Tidak ada kandidat mmproj.')
    if model:
        same=[p for p in c if p.parent==model.parent]
        if same: return sorted(same, key=lambda p:str(p))[0]
    return sorted(c, key=lambda p:str(p))[0]

def resolve_assets(config: AssetConfig, paths: RuntimePaths | None=None) -> AssetInfo:
    plat=detect_platform(); paths=paths or RuntimePaths.for_root(plat.root); paths.mkdirs(); token=_token(config)
    if config.model_source=='url':
        if not config.model_url: raise ValueError('MODEL_URL wajib diisi.')
        model=download_file(config.model_url, paths.model_dir/filename_from_url(config.model_url), token=token, backend=config.backend, force=config.force_download)
    elif config.model_source in {'local_path','drive_path'}:
        model=Path(config.model_path)
        if not model.exists(): raise FileNotFoundError(f'MODEL_PATH tidak ditemukan: {model}')
    elif config.model_source in {'kaggle_dataset','auto_scan'}: model=_largest(_model_candidates(_bases(config.model_source), config.model_name_pattern))
    else: raise ValueError(f'Unknown model_source: {config.model_source}')
    mm=None
    if config.mmproj_source=='none': mm=None
    elif config.mmproj_source=='url':
        if not config.mmproj_url: raise ValueError('MMPROJ_URL wajib diisi.')
        mm=download_file(config.mmproj_url, paths.mmproj_dir/filename_from_url(config.mmproj_url), token=token, backend=config.backend, force=config.force_download)
    elif config.mmproj_source in {'local_path','drive_path'}:
        mm=Path(config.mmproj_path)
        if not mm.exists(): raise FileNotFoundError(f'MMPROJ_PATH tidak ditemukan: {mm}')
    elif config.mmproj_source in {'kaggle_dataset','auto_scan'}: mm=_pick_mm(_mmproj_candidates(_bases(config.mmproj_source), config.mmproj_name_pattern), model)
    else: raise ValueError(f'Unknown mmproj_source: {config.mmproj_source}')
    print('===== ASSET SUMMARY ====='); print(f'MODEL:  {model} ({file_size_gib(model):.2f} GiB)')
    if mm: print(f'MMPROJ: {mm} ({file_size_gib(mm):.2f} GiB)'); print('Warning: vision/mmproj experimental; do not auto-test in startup.')
    else: print('MMPROJ: None (text-only)')
    write_state(paths.root, model_path=str(model), mmproj_path=str(mm or ''), vision_enabled=bool(mm))
    return AssetInfo(model, mm)

download_assets = resolve_assets
