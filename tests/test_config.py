import sys
import os
import pytest

# Insert package directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

from universal_llamacpp.config import PrebuiltConfig, AssetConfig, ServerConfig, TunnelConfig

def test_prebuilt_config_defaults():
    config = PrebuiltConfig()
    assert config.source == "auto"
    assert config.cuda_version == "12.8"
    assert config.force_download is False
    # Validate must succeed
    config.validate()


def test_prebuilt_config_validation():
    # Invalid source
    with pytest.raises(ValueError, match="PrebuiltConfig source must be one of"):
        PrebuiltConfig(source="invalid_source").validate()
        
    # Custom URL missing url
    with pytest.raises(ValueError, match="PrebuiltConfig url must be specified"):
        PrebuiltConfig(source="custom_url", url="").validate()
        
    # Local path missing path
    with pytest.raises(ValueError, match="PrebuiltConfig path must be specified"):
        PrebuiltConfig(source="local_path", path="").validate()


def test_asset_config_validation():
    # Invalid model source
    with pytest.raises(ValueError, match="AssetConfig model_source must be one of"):
        AssetConfig(model_source="invalid").validate()

    # Model url missing model_url
    with pytest.raises(ValueError, match="AssetConfig model_url must be provided"):
        AssetConfig(model_source="url", model_url="").validate()

    # MMProj missing path
    with pytest.raises(ValueError, match="AssetConfig mmproj_path must be provided"):
        AssetConfig(
            model_source="local_path",
            model_path="/some/model.gguf",
            mmproj_source="local_path",
            mmproj_path=""
        ).validate()


def test_server_config_self_correction():
    # Validate port range
    with pytest.raises(ValueError, match="ServerConfig port must be in range"):
        ServerConfig(port=999999).validate()

    # Validate microbatch self-correction (batch_size < ubatch_size)
    config = ServerConfig(batch_size=32, ubatch_size=64)
    with pytest.warns(UserWarning, match="batch_size .* is less than ubatch_size"):
        config.validate()
    
    # Assert self-correction occurred
    assert config.batch_size == 64


def test_tunnel_config_validation():
    # Invalid provider
    with pytest.raises(ValueError, match="TunnelConfig provider must be one of"):
        TunnelConfig(provider="invalid").validate()

    # Valid Cloudflare
    config = TunnelConfig(provider="cloudflare")
    config.validate()
