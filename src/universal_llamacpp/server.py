import os
import sys
import time
import json
import subprocess
import requests
from dataclasses import dataclass
from typing import Optional, Dict, Any, List

from .config import ServerConfig
from .prebuilt import PrebuiltInfo
from .assets import AssetInfo

@dataclass
class ServerInfo:
    pid: int
    port: int
    model_alias: str
    command_run: str
    log_file: str
    is_ready: bool = False

STATE_FILE = "runtime_state.json"
COMMAND_FILE = "llama-server.command.txt"
LOG_FILE = "llama-server.log"

def get_state_file_path() -> str:
    """Gets the absolute path of runtime_state.json based on environment."""
    if os.path.exists("/kaggle/working"):
        return os.path.join("/kaggle/working", STATE_FILE)
    elif os.path.exists("/content"):
        return os.path.join("/content", STATE_FILE)
    return os.path.abspath(STATE_FILE)


def get_log_file_path() -> str:
    """Gets the absolute path of llama-server.log based on environment."""
    if os.path.exists("/kaggle/working"):
        return os.path.join("/kaggle/working", LOG_FILE)
    elif os.path.exists("/content"):
        return os.path.join("/content", LOG_FILE)
    return os.path.abspath(LOG_FILE)


def get_command_file_path() -> str:
    """Gets the absolute path of llama-server.command.txt based on environment."""
    if os.path.exists("/kaggle/working"):
        return os.path.join("/kaggle/working", COMMAND_FILE)
    elif os.path.exists("/content"):
        return os.path.join("/content", COMMAND_FILE)
    return os.path.abspath(COMMAND_FILE)


def write_runtime_state(state: Dict[str, Any]) -> None:
    """Writes the current server runtime state to runtime_state.json."""
    path = get_state_file_path()
    try:
        with open(path, "w") as f:
            json.dump(state, f, indent=4)
    except Exception as e:
        print(f"Warning: Failed to write runtime state file: {e}")


def read_runtime_state() -> Dict[str, Any]:
    """Reads and returns the current server runtime state from runtime_state.json."""
    path = get_state_file_path()
    if os.path.exists(path):
        try:
            with open(path, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def build_command(config: ServerConfig, assets: AssetInfo, prebuilt: PrebuiltInfo) -> List[str]:
    """
    Compiles standard config parameters, asset file paths, and prebuilt settings
    into a command list suitable for launching the llama-server process.
    """
    cmd = [
        prebuilt.llama_server_path,
        "--model", assets.model_path,
        "--alias", config.model_alias,
        "--host", config.host,
        "--port", str(config.port),
        "--ctx-size", str(config.ctx_size),
        "--batch-size", str(config.batch_size),
        "--ubatch-size", str(config.ubatch_size),
        "--n-gpu-layers", str(config.gpu_layers),
        "--split-mode", config.split_mode,
        "--threads", str(config.threads),
        "--parallel", str(config.parallel),
        "--reasoning-format", config.reasoning_format,
    ]

    # Handle contiguous batching & metrics
    if config.cont_batching:
        cmd.append("--cont-batching")
    if config.metrics:
        cmd.append("--metrics")
    if config.verbose:
        cmd.append("--verbose")
    if config.no_warmup:
        cmd.append("--no-warmup")

    # Optional Tensor Split
    if config.tensor_split and config.gpu_layers > 0:
        cmd.extend(["--tensor-split", config.tensor_split])

    # Optional Vision Support (mmproj)
    # Check if enable_vision resolves true
    has_vision = False
    if config.enable_vision == "auto":
        has_vision = assets.mmproj_path is not None
    elif config.enable_vision is True:
        has_vision = True

    if has_vision:
        if not assets.mmproj_path:
            raise FileNotFoundError("Vision is enabled (enable_vision=True), but no mmproj asset is resolved.")
        cmd.extend(["--mmproj", assets.mmproj_path])
        
        # If projector offload is disabled, pass specific flag to llama.cpp
        if not config.mmproj_offload:
            cmd.extend(["--mmproj-offload", "false"])

    # Optional API Key Authentication
    if config.api_key:
        cmd.extend(["--api-key", config.api_key])

    return cmd


def start_server(config: ServerConfig, assets: AssetInfo, prebuilt: PrebuiltInfo) -> ServerInfo:
    """
    Starts the llama-server background daemon process, logs instructions,
    and returns a ServerInfo tracking instance.
    """
    config.validate()
    
    # 1. Stop any existing background servers first to avoid port conflicts
    stop_all()

    # 2. Build execution command
    cmd = build_command(config, assets, prebuilt)
    cmd_str = " ".join(cmd)
    
    # Write command to command file on disk
    cmd_path = get_command_file_path()
    try:
        with open(cmd_path, "w") as f:
            f.write(cmd_str)
    except Exception:
        pass

    # 3. Configure execution environment
    env = os.environ.copy()
    
    # Inject library path to prevent shared object loading crashes (.so files)
    if prebuilt.library_path:
        old_ld = env.get("LD_LIBRARY_PATH", "")
        env["LD_LIBRARY_PATH"] = f"{prebuilt.library_path}:{old_ld}" if old_ld else prebuilt.library_path
        
    # Inject active GPU layers visibility limit
    if config.cuda_visible_devices:
        env["CUDA_VISIBLE_DEVICES"] = config.cuda_visible_devices

    # 4. Open background log file
    log_path = get_log_file_path()
    log_file_handle = open(log_path, "w")

    print(f"Launching llama-server in background...")
    print(f"  Command: {cmd_str[:120]}...")
    print(f"  Logs path: {log_path}")

    # 5. Launch process
    process = subprocess.Popen(
        cmd,
        stdout=log_file_handle,
        stderr=subprocess.STDOUT,
        env=env,
        text=True,
        close_fds=True
    )

    # 6. Save runtime state file
    state = {
        "pid": process.pid,
        "port": config.port,
        "model_alias": config.model_alias,
        "command": cmd_str,
        "log_file": log_path,
        "started_at": time.time(),
        "status": "starting"
    }
    write_runtime_state(state)

    # 7. Print immediate tracking parameters
    print(f"Server launched with Background PID: {process.pid}")
    
    # Return ServerInfo
    return ServerInfo(
        pid=process.pid,
        port=config.port,
        model_alias=config.model_alias,
        command_run=cmd_str,
        log_file=log_path,
        is_ready=False
    )


def wait_until_ready(port: int, timeout_s: int = 120) -> bool:
    """
    Polls the local server's `/health` endpoint repeatedly until it becomes active,
    or throws a TimeoutError.
    """
    url = f"http://127.0.0.1:{port}/health"
    start_time = time.time()
    
    print(f"Waiting for server to become healthy at {url} (Timeout: {timeout_s}s)...")
    
    while time.time() - start_time < timeout_s:
        try:
            # Check server PID process status to see if it crashed early
            state = read_runtime_state()
            pid = state.get("pid")
            if pid:
                import psutil
                if not psutil.pid_exists(pid):
                    print("\n[CRITICAL ERROR] Server background process crashed during startup! Please inspect the log file.")
                    return False
                    
            response = requests.get(url, timeout=2)
            if response.status_code == 200:
                # Some versions return json with {"status": "ok"} or similar
                data = response.json()
                if data.get("status") in {"ok", "healthy"} or "status" in data:
                    print("\nSTATUS: READY")
                    
                    # Update runtime state to active
                    state["status"] = "ready"
                    write_runtime_state(state)
                    return True
        except requests.RequestException:
            pass
            
        print(".", end="", flush=True)
        time.sleep(2)
        
    print(f"\n[TIMEOUT] Server did not become ready within {timeout_s} seconds.")
    return False


def stop_all() -> None:
    """
    Finds and terminates any running llama-server processes based on the
    PID stored in the local runtime state or by searching active system processes.
    """
    # 1. Try to terminate stored process from runtime_state.json
    state = read_runtime_state()
    pid = state.get("pid")
    
    import psutil
    
    if pid and psutil.pid_exists(pid):
        print(f"Stopping background llama-server process (PID: {pid})...")
        try:
            p = psutil.Process(pid)
            p.terminate()
            p.wait(timeout=5)
            print("Server process terminated successfully.")
        except Exception:
            try:
                print("Force killing server process...")
                p.kill()
            except Exception:
                pass

    # 2. Safety scanner: Kill any other active llama-server processes on the system
    # to prevent port conflicts
    for proc in psutil.process_iter(["pid", "name"]):
        try:
            name = proc.info["name"] or ""
            if "llama-server" in name or "llama_server" in name:
                print(f"Killing orphan system process: {name} (PID: {proc.info['pid']})")
                proc.kill()
        except Exception:
            pass

    # 3. Clear/Reset state file
    state_path = get_state_file_path()
    if os.path.exists(state_path):
        try:
            os.remove(state_path)
        except Exception:
            pass
