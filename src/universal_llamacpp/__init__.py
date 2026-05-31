from .platform import detect_platform, PlatformInfo
from .config import PrebuiltConfig, AssetConfig, ServerConfig, TunnelConfig, to_dict
from .downloader import ensure_aria2c, download_file
from .prebuilt import ensure_prebuilt, PrebuiltInfo
from .assets import resolve_assets, AssetInfo
from .server import start_server, wait_until_ready, stop_all, read_runtime_state, ServerInfo
from .api_tests import test_models_endpoint, test_chat_completion, test_vision_completion
from .tunnels import start_tunnel, stop_tunnels, TunnelInfo
from .diagnostics import (
    print_environment,
    print_gpu,
    print_storage,
    print_runtime_state,
    print_processes,
    print_server_log,
    print_tunnel_log,
    test_public_urls,
    print_status,
    diagnose_error
)

# Backwards compatibility wrappers as requested in PRD
def download_assets(config: AssetConfig) -> AssetInfo:
    """Compatibility alias mapping to resolve_assets."""
    return resolve_assets(config)

def start_llama_server(config: ServerConfig, assets: AssetInfo, prebuilt: PrebuiltInfo) -> ServerInfo:
    """Compatibility alias mapping to start_server."""
    return start_server(config, assets, prebuilt)

def start_ngrok_tunnel(port: int, authtoken: str) -> TunnelInfo:
    """Compatibility alias mapping to start_ngrok_tunnel from tunnels module."""
    from .tunnels import start_ngrok_tunnel as _start_ngrok
    return _start_ngrok(port, authtoken)
