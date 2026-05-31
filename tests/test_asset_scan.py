import sys
import os
import pytest

# Insert package directory to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../src")))

from universal_llamacpp.assets import scan_for_models, scan_for_mmproj

def test_asset_scanning_logic(tmp_path):
    # Setup temporary directory structure imitating model dataset folder
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    
    # Create dummy files
    model_file_1 = model_dir / "llama-3-8b-instruct.gguf"
    model_file_2 = model_dir / "llama-3-8b-instruct-mmproj.gguf"
    model_file_3 = model_dir / "phi-3-mini.gguf"
    
    # Write empty content to mock sizes
    model_file_1.write_text("dummy model 1")
    model_file_2.write_text("dummy mmproj")
    model_file_3.write_text("dummy model 2")

    # 1. Test scanning for main LLM models (should exclude mmproj)
    models = scan_for_models(str(model_dir), pattern="*.gguf", exclude_substrings=["mmproj"])
    
    # Verify llama-3-8b-instruct.gguf and phi-3-mini.gguf are found, but not mmproj
    basenames = [os.path.basename(m) for m in models]
    assert "llama-3-8b-instruct.gguf" in basenames
    assert "phi-3-mini.gguf" in basenames
    assert "llama-3-8b-instruct-mmproj.gguf" not in basenames
    assert len(models) == 2

    # 2. Test scanning for MMProj vision projectors (should match mmproj)
    projectors = scan_for_mmproj(str(model_dir), pattern="*mmproj*.gguf")
    proj_basenames = [os.path.basename(p) for p in projectors]
    
    assert "llama-3-8b-instruct-mmproj.gguf" in proj_basenames
    assert len(projectors) == 1
