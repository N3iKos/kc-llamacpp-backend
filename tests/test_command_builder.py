import sys
import os
import pytest

# Insert package directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

from universal_llamacpp.config import ServerConfig
from universal_llamacpp.assets import AssetInfo
from universal_llamacpp.prebuilt import PrebuiltInfo
from universal_llamacpp.server import build_command

def test_command_builder_basic():
    # Setup mock assets & prebuilt info
    assets = AssetInfo(
        model_path="/mock/path/model.gguf",
        mmproj_path=None,
        model_size_gb=4.5
    )
    prebuilt = PrebuiltInfo(
        llama_server_path="/mock/path/bin/llama-server",
        llama_cli_path="/mock/path/bin/llama-cli"
    )

    # Basic text server configuration
    config = ServerConfig(
        model_alias="test-model",
        port=9090,
        ctx_size=4096,
        batch_size=128,
        ubatch_size=32,
        gpu_layers=45,
        threads=8,
        parallel=2
    )

    cmd = build_command(config, assets, prebuilt)

    # Assert basic flags are correctly set
    assert cmd[0] == "/mock/path/bin/llama-server"
    
    assert "--model" in cmd
    assert cmd[cmd.index("--model") + 1] == "/mock/path/model.gguf"
    
    assert "--alias" in cmd
    assert cmd[cmd.index("--alias") + 1] == "test-model"
    
    assert "--port" in cmd
    assert cmd[cmd.index("--port") + 1] == "9090"
    
    assert "--ctx-size" in cmd
    assert cmd[cmd.index("--ctx-size") + 1] == "4096"
    
    assert "--batch-size" in cmd
    assert cmd[cmd.index("--batch-size") + 1] == "128"
    
    assert "--ubatch-size" in cmd
    assert cmd[cmd.index("--ubatch-size") + 1] == "32"
    
    assert "--n-gpu-layers" in cmd
    assert cmd[cmd.index("--n-gpu-layers") + 1] == "45"

    assert "--threads" in cmd
    assert cmd[cmd.index("--threads") + 1] == "8"
    
    assert "--parallel" in cmd
    assert cmd[cmd.index("--parallel") + 1] == "2"

    assert "--cont-batching" in cmd
    assert "--metrics" in cmd


def test_command_builder_multimodal_and_auth():
    # Setup mock assets with MMProj & Auth Configs
    assets = AssetInfo(
        model_path="/mock/path/model.gguf",
        mmproj_path="/mock/path/vision-projector.gguf",
        model_size_gb=4.5
    )
    prebuilt = PrebuiltInfo(
        llama_server_path="/mock/path/bin/llama-server",
        llama_cli_path="/mock/path/bin/llama-cli"
    )

    config = ServerConfig(
        enable_vision=True,
        mmproj_offload=False, # Disable projector VRAM offload
        api_key="sk-secret-12345"
    )

    cmd = build_command(config, assets, prebuilt)

    # Verify MMProj is correctly passed
    assert "--mmproj" in cmd
    assert cmd[cmd.index("--mmproj") + 1] == "/mock/path/vision-projector.gguf"
    
    # Verify offload disabled flag is present
    assert "--mmproj-offload" in cmd
    assert cmd[cmd.index("--mmproj-offload") + 1] == "false"

    # Verify API key authentication flag is appended
    assert "--api-key" in cmd
    assert cmd[cmd.index("--api-key") + 1] == "sk-secret-12345"
