from __future__ import annotations
import subprocess, requests
from .config import RuntimePaths
from .platform import detect_platform, print_environment
from .utils import read_state, tail

def print_gpu(): subprocess.run(['bash','-lc','nvidia-smi || true'], check=False)
def print_storage(): subprocess.run(['bash','-lc',f'df -h {detect_platform().root} /tmp 2>/dev/null || df -h'], check=False)
def print_runtime_state(): print(read_state())
def print_processes(): subprocess.run(['bash','-lc',"ps -eo pid,ppid,pcpu,pmem,etime,cmd | grep -E 'llama-server|cloudflared|ngrok|PID' | grep -v grep || true"], check=False)
def print_server_log(lines=200): print(tail(RuntimePaths.for_root(detect_platform().root).logs_dir/'llama-server.log', lines))
def print_tunnel_log(lines=200):
    p=RuntimePaths.for_root(detect_platform().root).logs_dir; print('===== cloudflared.log ====='); print(tail(p/'cloudflared.log', lines)); print('\n===== ngrok.log ====='); print(tail(p/'ngrok.log', lines))
def test_public_urls():
    base=read_state().get('public_base_url','')
    if not base: print('No public_base_url in state.'); return
    for path in ['/models']:
        url=base.rstrip('/')+path
        try: r=requests.get(url, timeout=20); print(url, r.status_code, r.text[:300])
        except Exception as e: print(url, 'ERROR', repr(e))
def diagnose_error():
    print_environment(); print('\n===== PROCESSES ====='); print_processes(); print('\n===== STATE ====='); print_runtime_state(); print('\n===== SERVER LOG ====='); print_server_log(240); print('\n===== TUNNEL LOG ====='); print_tunnel_log(160)
