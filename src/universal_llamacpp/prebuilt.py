from __future__ import annotations
import os, shutil, subprocess
from pathlib import Path
import requests
from .config import PrebuiltConfig, PrebuiltInfo, RuntimePaths
from .downloader import download_file, extract_archive, filename_from_url
from .platform import detect_platform
from .utils import chmod_exec, find_first, scan_files, write_state

def _latest_asset(repo: str, cuda_version: str) -> str:
    r=requests.get(f'https://api.github.com/repos/{repo}/releases/latest', timeout=30); r.raise_for_status()
    m=[]
    for a in r.json().get('assets',[]):
        name=a.get('name',''); url=a.get('browser_download_url','')
        if name.endswith('.tar.gz') and f'cuda-{cuda_version}' in name and 'amd64' in name: m.append((name,url))
    if not m: raise RuntimeError(f'Tidak menemukan prebuilt cuda-{cuda_version} amd64 di {repo}.')
    return sorted(m)[0][1]

def runtime_env(home: Path, devices: str='0,1') -> dict[str,str]:
    env=os.environ.copy(); env['CUDA_VISIBLE_DEVICES']=devices
    env['LD_LIBRARY_PATH']=':'.join([str(home),'/usr/local/cuda-12.8/lib64','/usr/local/cuda/lib64','/usr/local/nvidia/lib64',env.get('LD_LIBRARY_PATH','')])
    return env

def _from_path(path: str | Path):
    p=Path(path)
    if not p.exists(): raise FileNotFoundError(f'Prebuilt path tidak ditemukan: {p}')
    if p.is_file() and p.name=='llama-server': server=p; home=p.parent
    else:
        server=find_first([p], 'llama-server')
        if not server: raise FileNotFoundError(f'llama-server tidak ditemukan di {p}')
        home=server.parent
    cli=find_first([home,p], 'llama-cli'); chmod_exec(server)
    if cli: chmod_exec(cli)
    return server, cli, home

def ensure_prebuilt(config: PrebuiltConfig, paths: RuntimePaths | None=None) -> PrebuiltInfo:
    plat=detect_platform(); paths=paths or RuntimePaths.for_root(plat.root); paths.mkdirs()
    if config.source=='auto':
        existing=find_first([paths.prebuilt_dir], 'llama-server')
        if existing and not config.force_download: server,cli,home=_from_path(paths.prebuilt_dir)
        else:
            url=_latest_asset(config.repo, config.cuda_version); arc=paths.downloads_dir/filename_from_url(url)
            download_file(url, arc, backend='aria2', force=config.force_download)
            if paths.prebuilt_dir.exists():
                for c in paths.prebuilt_dir.iterdir(): shutil.rmtree(c) if c.is_dir() else c.unlink()
            extract_archive(arc, paths.prebuilt_dir); server,cli,home=_from_path(paths.prebuilt_dir)
    elif config.source=='custom_url':
        if not config.url: raise ValueError('PREBUILT_URL wajib diisi.')
        arc=paths.downloads_dir/filename_from_url(config.url); download_file(config.url, arc, backend='aria2', force=config.force_download)
        custom=paths.prebuilt_dir/'custom';
        if custom.exists() and config.force_download: shutil.rmtree(custom)
        extract_archive(arc, custom); server,cli,home=_from_path(custom)
    elif config.source in {'local_path','drive_path'}: server,cli,home=_from_path(config.path)
    elif config.source=='kaggle_dataset':
        cand=scan_files(['/kaggle/input'], 'llama-server')
        if not cand: raise FileNotFoundError('Tidak ada llama-server di /kaggle/input.')
        server,cli,home=_from_path(cand[0])
    else: raise ValueError(f'Unknown prebuilt source: {config.source}')
    env=runtime_env(home); info=PrebuiltInfo(server,cli,home,env)
    print('===== LLAMA VERSION ====='); subprocess.run([str(server),'--version'], env=env, check=False)
    print('\n===== CUDA DEVICES ====='); subprocess.run([str(server),'--list-devices'], env=env, check=False)
    write_state(paths.root, llama_server_path=str(server), llama_cli_path=str(cli or ''), llama_home=str(home))
    return info
