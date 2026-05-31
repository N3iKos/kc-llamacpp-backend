from __future__ import annotations
import json, subprocess, time
from .config import AssetInfo, PrebuiltInfo, RuntimePaths, ServerConfig, ServerInfo
from .platform import detect_platform
from .utils import kill_pidfile, shell, tail, write_state

def build_server_command(config: ServerConfig, assets: AssetInfo, prebuilt: PrebuiltInfo):
    use_vision=False
    if config.enable_vision=='auto': use_vision=bool(assets.mmproj_path and assets.mmproj_path.exists())
    elif config.enable_vision is True or str(config.enable_vision).lower()=='true':
        if not assets.mmproj_path or not assets.mmproj_path.exists(): raise FileNotFoundError('ENABLE_VISION=True tapi mmproj tidak tersedia.')
        use_vision=True
    cmd=[str(prebuilt.llama_server_path),'--model',str(assets.model_path),'--alias',config.model_alias,'--host',config.host,'--port',str(config.port),'--ctx-size',str(config.ctx_size),'--batch-size',str(config.batch_size),'--ubatch-size',str(config.ubatch_size),'--n-gpu-layers',str(config.gpu_layers),'--split-mode',config.split_mode,'--tensor-split',config.tensor_split,'--threads',str(config.threads),'--parallel',str(config.parallel),'--reasoning-format',config.reasoning_format,'--chat-template-kwargs',json.dumps({'enable_thinking':config.enable_thinking})]
    if config.cont_batching: cmd.append('--cont-batching')
    if config.metrics: cmd.append('--metrics')
    if config.verbose: cmd.append('--verbose')
    if config.no_warmup: cmd.append('--no-warmup')
    if config.api_key: cmd += ['--api-key', config.api_key]
    if use_vision:
        cmd += ['--mmproj', str(assets.mmproj_path)]
        cmd.append('--mmproj-offload' if config.mmproj_offload else '--no-mmproj-offload')
        if config.image_min_tokens is not None: cmd += ['--image-min-tokens', str(config.image_min_tokens)]
        if config.image_max_tokens is not None: cmd += ['--image-max-tokens', str(config.image_max_tokens)]
    return cmd, use_vision

def start_server(config: ServerConfig, assets: AssetInfo, prebuilt: PrebuiltInfo, paths: RuntimePaths | None=None) -> ServerInfo:
    plat=detect_platform(); paths=paths or RuntimePaths.for_root(plat.root); paths.mkdirs()
    log=paths.logs_dir/'llama-server.log'; pidfile=paths.logs_dir/'llama-server.pid'; cmdfile=paths.logs_dir/'llama-server.command.txt'
    kill_pidfile(pidfile); shell('pkill -f llama-server 2>/dev/null || true'); log.unlink(missing_ok=True)
    cmd, vision=build_server_command(config, assets, prebuilt); cmdfile.write_text(' \\\n  '.join(cmd)+'\n')
    env=dict(prebuilt.env); env['CUDA_VISIBLE_DEVICES']=config.cuda_visible_devices
    proc=subprocess.Popen(cmd, stdout=open(log,'w'), stderr=subprocess.STDOUT, env=env)
    pidfile.write_text(str(proc.pid))
    info=ServerInfo(proc.pid, f'http://127.0.0.1:{config.port}/v1', config.model_alias, cmd, log, pidfile)
    write_state(paths.root, server_pid=proc.pid, server_log=str(log), server_command=str(cmdfile), port=config.port, model_alias=config.model_alias, local_base_url=info.local_base_url, vision_active=vision)
    print(f'Started llama-server PID={proc.pid}'); print(f'Model alias: {config.model_alias}'); print(f'Vision active: {vision}'); print(f'Log: {log}')
    time.sleep(5); return info

def wait_until_ready(port: int=8080, timeout_s: int=900, paths: RuntimePaths | None=None) -> bool:
    import requests
    plat=detect_platform(); paths=paths or RuntimePaths.for_root(plat.root); log=paths.logs_dir/'llama-server.log'; pidfile=paths.logs_dir/'llama-server.pid'; start=time.time()
    while time.time()-start < timeout_s:
        try:
            r=requests.get(f'http://127.0.0.1:{port}/health', timeout=5); print('health:', r.text)
            if r.status_code==200 and '"status":"ok"' in r.text: return True
        except Exception as e: print('health error:', repr(e))
        if pidfile.exists():
            pid=pidfile.read_text().strip(); alive=subprocess.run(['bash','-lc',f'kill -0 {pid} 2>/dev/null'], check=False).returncode==0
            if not alive: print('llama-server process mati.'); print(tail(log,200)); return False
        print(tail(log,24)); time.sleep(10)
    print('Timeout menunggu server ready.'); print(tail(log,240)); return False

def stop_server(paths: RuntimePaths | None=None):
    plat=detect_platform(); paths=paths or RuntimePaths.for_root(plat.root); kill_pidfile(paths.logs_dir/'llama-server.pid'); shell('pkill -f llama-server 2>/dev/null || true'); print('llama-server stopped.')

start_llama_server = start_server
