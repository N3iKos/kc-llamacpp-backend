# Universal Kaggle/Colab llama.cpp Backend Runner

A high-performance, universal backend serving framework specifically optimized for running local GGUF models via `llama.cpp` on cloud notebooks (Google Colab and Kaggle) with background processes, public secure tunnels, and rich diagnostic suites.

---

## 🌟 Key Features
- **Clean Notebooks**: Move complex python serving logic into a robust, unit-tested package. Jupyter cells contain only short configs.
- **Multimodal Vision Integration**: Support for text-only and optional visual LLMs (`mmproj`) using separate, non-blocking evaluation triggers.
- **Prebuilt Registry**: Resolves compatible Linux CUDA binaries automatically from `ai-dock/llama.cpp-cuda`, or imports from Kaggle datasets, Google Drive, and custom URLs.
- **Asset Discovery**: Auto-scans Kaggle inputs (`/kaggle/input/**/*.gguf`) and Google Colab paths, excluding projector weights for main models, and prioritizing the largest GGUF candidate.
- **Dual Tunnels**: Instant public URL exposure using Cloudflare Quick Tunnel (no account required) or Ngrok HTTP Tunnel (authtoken-based).
- **Automated Fault Diagnostics**: Actionable error analyzer checking process states, tailing server logs, monitoring disk space, and checking CUDA or VRAM allocations.
- **OpenAI Compatible REST API**: Fully simulated endpoints for `/v1/models` and `/v1/chat/completions` default to alias `local`.

---

## 📁 Repository Structure
```text
universal-llamacpp/
├── README.md
├── pyproject.toml
├── requirements.txt
├── notebooks/
│   ├── kaggle_runner.ipynb      # Clean 5-cell Kaggle server
│   ├── colab_runner.ipynb       # Param-driven Google Colab server
│   └── diagnostics.ipynb        # Standalone diagnostics tool
├── src/
│   └── universal_llamacpp/
│       ├── __init__.py          # Entrypoint facade
│       ├── platform.py          # OS & GPU hardware parser
│       ├── config.py            # Typed dataclasses & validations
│       ├── prebuilt.py          # Llama-server downloader & verifier
│       ├── assets.py            # GGUF recursively-scanning algorithm
│       ├── downloader.py        # Aria2c & requests downloader
│       ├── server.py            # Background serving lifecycle
│       ├── api_tests.py         # OpenAI compatibility checks
│       ├── tunnels.py           # Cloudflare & Ngrok launchers
│       ├── diagnostics.py       # Live logs & fault-analyzer
│       └── utils.py             # File extractions & system utils
├── examples/
│   ├── app_config_openai_compatible.md
│   ├── kaggle_dataset_layout.md
│   └── model_matrix.md
└── tests/
    ├── test_config.py
    ├── test_asset_scan.py
    └── test_command_builder.py
```

---

## 🚀 Quickstart Guides

### 1. Serve on Google Colab
1. Open the [colab_runner.ipynb](notebooks/colab_runner.ipynb).
2. Configure parameters directly inside the interactive forms panel (e.g., set `MODEL_URL` or mount Google Drive).
3. Execute the setup cells. A public tunnel link (like `https://xxxx.trycloudflare.com/v1`) will be logged.

### 2. Serve on Kaggle
1. Attach your GGUF model dataset in the Kaggle notebook.
2. Load [kaggle_runner.ipynb](notebooks/kaggle_runner.ipynb).
3. Set your parameters at the top of the cells (e.g., `TUNNEL_PROVIDER = "cloudflare"`).
4. Run all cells to serving and discover endpoints!

---

## ⚙️ Core Configuration Schemas

### A. PrebuiltConfig
```python
PrebuiltConfig(
    source="auto",           # "auto", "custom_url", "kaggle_dataset", "drive_path", "local_path"
    url="",                  # Used if source="custom_url"
    path="",                 # Used if source="drive_path" or "local_path"
    cuda_version="12.8",
    force_download=False
)
```

### B. AssetConfig
```python
AssetConfig(
    model_source="url",      # "url", "kaggle_dataset", "drive_path", "local_path", "auto_scan"
    model_url="https://...",
    mmproj_source="none",    # "none", "url", "kaggle_dataset", "drive_path", "local_path", "auto_scan"
    hf_token="",             # Hugging Face access token
    backend="aria2",         # "aria2" or "requests"
    force_download=False
)
```

---

## 🛠️ Automated Fault Diagnostics
If your model or background tunnel crashes, simply call:
```python
import universal_llamacpp as runner
runner.diagnose_error()
```
The diagnosis engine will automatically:
1. Scan for missing internet triggers or offline platforms.
2. Trace background server processes and check if they crashed.
3. Slice the last 15 lines of `llama-server.log` to check for Out of Memory (OOM), library linkage failures, or corrupted weights.
4. Verify if trycloudflare endpoints are blocked by local DNS or mobile adblockers.
