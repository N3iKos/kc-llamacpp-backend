from __future__ import annotations
import re, subprocess, time
from pathlib import Path
import requests
from .config import RuntimePaths, TunnelConfig, TunnelInfo
from .downloader import download_file, extract_archive
from .platform import detect_platform
from .utils import chmod_exec, get_secret_or_env, kill_pidfile, tail, token_preview, write_state

CLOUDFLARED_URL='https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64'
NGROK_URL='https://bin.equinox.io/c/bNyj1mQVY4c/ngrok-v3-stable-linux-amd64.zip'

def ensure_cloudflared(paths=None):
    plat=detect_platform(); paths=paths or RuntimePaths.for_root(plat.root); paths.mkdirs(); binary=paths.cloudflared_dir/'cloudflared'
    if not binary.exists(): download_file(CLOUDFLARED_URL, binary, backend='requests'); chmod_exec(binary)
    subprocess.run([str(binary),'--version'], check=False); return binary

def start_cloudflare_tunnel(config: TunnelConfig, paths=None):
    plat=detect_platform(); paths=paths or RuntimePaths.for_root(plat.root); b=Path(config.cloudflared_path) if config.cloudflared_path else ensure_cloudflared(paths)
    pidfile=paths.logs_dir/'cloudflared.pid'; log=paths.logs_dir/'cloudflared.log'; kill_pidfile(pidfile); log.unlink(missing_ok=True)
    proc=subprocess.Popen([str(b),'tunnel','--url',f'http://127.0.0.1:{config.port}'], stdout=open(log,'w'), stderr=subprocess.STDOUT)
    pidfile.write_text(str(proc.pid)); pat=re.compile(r'https://[-a-zA-Z0-9.]+\.trycloudflare\.com'); url=''; end=time.time()+90
    while time.time()<end:
        txt=tail(log,200); m=pat.search(txt)
        if m: url=m.group(0); break
        if proc.poll() is not None: raise RuntimeError('cloudflared mati.\n'+tail(log,200))
        time.sleep(2)
    if not url: raise TimeoutError('Tidak menemukan URL trycloudflare.\n'+tail(log,200))
    info=TunnelInfo('cloudflare', url, url.rstrip('/')+'/v1', proc.pid, log); write_state(paths.root, tunnel_provider='cloudflare', public_url=url, public_base_url=info.public_base_url, cloudflared_pid=proc.pid); return info

def ensure_ngrok(paths=None):
    plat=detect_platform(); paths=paths or RuntimePaths.for_root(plat.root); paths.mkdirs(); b=paths.ngrok_dir/'ngrok'
    if not b.exists():
        arc=paths.ngrok_dir/'ngrok.zip'; download_file(NGROK_URL, arc, backend='aria2'); extract_archive(arc, paths.ngrok_dir); chmod_exec(b)
    subprocess.run([str(b),'version'], check=False); return b

def start_ngrok_tunnel(config: TunnelConfig, paths=None):
    plat=detect_platform(); paths=paths or RuntimePaths.for_root(plat.root); b=ensure_ngrok(paths)
    token=config.ngrok_authtoken.strip() or get_secret_or_env(config.ngrok_secret_label).strip()
    if not token or ' ' in token or '\n' in token: raise ValueError('Ngrok token kosong atau format salah.')
    print('Ngrok token:', token_preview(token)); subprocess.run([str(b),'config','add-authtoken',token], stdout=subprocess.DEVNULL, check=True)
    pidfile=paths.logs_dir/'ngrok.pid'; log=paths.logs_dir/'ngrok.log'; kill_pidfile(pidfile); subprocess.run(['bash','-lc',"pkill -f 'ngrok http' 2>/dev/null || true"], check=False); log.unlink(missing_ok=True)
    proc=subprocess.Popen([str(b),'http',str(config.port),'--log=stdout'], stdout=open(log,'w'), stderr=subprocess.STDOUT); pidfile.write_text(str(proc.pid))
    url=''; end=time.time()+90
    while time.time()<end:
        try:
            data=requests.get('http://127.0.0.1:4040/api/tunnels', timeout=3).json()
            for t in data.get('tunnels',[]):
                u=t.get('public_url','')
                if u.startswith('https://'): url=u; break
        except Exception: pass
        if url: break
        if proc.poll() is not None: raise RuntimeError('ngrok mati.\n'+tail(log,200))
        time.sleep(2)
    if not url: raise TimeoutError('Tidak menemukan URL ngrok.\n'+tail(log,200))
    info=TunnelInfo('ngrok', url, url.rstrip('/')+'/v1', proc.pid, log); write_state(paths.root, tunnel_provider='ngrok', public_url=url, public_base_url=info.public_base_url, ngrok_pid=proc.pid); return info

def start_tunnel(config: TunnelConfig, paths=None):
    if config.provider=='none': print('Tunnel disabled.'); return None
    if config.provider=='cloudflare': return start_cloudflare_tunnel(config, paths)
    if config.provider=='ngrok': return start_ngrok_tunnel(config, paths)
    raise ValueError(f'Unknown tunnel provider: {config.provider}')

def print_app_urls(public_base_url: str, model='local', api_key='local'):
    base=public_base_url.rstrip('/'); print('\nSTATUS: READY'); print('\nOpenAI Base URL:'); print(base); print('\nCompletion URL:'); print(base+'/chat/completions'); print('\nModel URL:'); print(base+'/models'); print('\nModel ID:'); print(model); print('\nAPI Key:'); print(api_key or 'local')
