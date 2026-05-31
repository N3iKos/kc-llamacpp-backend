from universal_llamacpp import ServerConfig, PrebuiltConfig, AssetConfig

def test_defaults():
    assert ServerConfig().model_alias == 'local'
    assert PrebuiltConfig().source == 'auto'
    assert AssetConfig().backend == 'aria2'
