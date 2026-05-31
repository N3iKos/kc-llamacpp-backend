from pathlib import Path
from universal_llamacpp.config import ServerConfig, AssetInfo, PrebuiltInfo
from universal_llamacpp.server import build_server_command

def test_command_has_alias():
    prebuilt = PrebuiltInfo(Path('/bin/echo'), None, Path('/bin'), {})
    assets = AssetInfo(Path('/tmp/model.gguf'), None)
    cmd, vision = build_server_command(ServerConfig(model_alias='local'), assets, prebuilt)
    assert '--alias' in cmd
    assert 'local' in cmd
    assert vision is False
