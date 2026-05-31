# Model Optimization Configurations

Cloud notebooks like Google Colab and Kaggle have strict VRAM and RAM allocation limits (typically 15-16 GB on T4 GPUs). Utilizing suboptimal serving arguments can lead to sudden Out of Memory (OOM) kernel crashes. Refer to the matrix below for optimal setups.

---

## 1. Parameters Reference Table

| Model Size | Family Candidates | Context Size | GPU Layers | Batch Size | UBatch Size | Parallel | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Smaller (4B–9B)** | Llama-3-8B, Qwen2.5-7B, Gemma-2-9B | `8192` | `999` (All) | `512` | `128` | `1` | Fast execution; plenty of leftover VRAM. |
| **Medium (14B–22B)** | Qwen2.5-14B, Phi-3-Medium | `4096` | `999` (All) | `256` | `64` | `1` | Very stable on 16GB GPU VRAM. |
| **Large (26B–32B)** | Qwen2.5-32B, Command-R-35B | `2048` or `8192` | `999` (All) | `256` | `64` | `1` | Set `ctx_size=2048` to prevent KV cache VRAM OOM on T4. |
| **Multimodal Vision** | Gemma-3-8B-V, SmolVLM, Qwen2.5-VL | `2048` | `999` (All) | `128` | `32` | `1` | Set `mmproj_offload=False` and `no_warmup=True` for stability. |

---

## 2. Key Optimization Strategies

### A. Context Size (`ctx_size`) vs VRAM OOM
The KV cache size scales linearly with the context length and the number of active context slots (`parallel` count). If a model is near your maximum VRAM capability:
- Decrease `ctx_size` to `2048` or `4096`.
- Keep `parallel` to `1`.

### B. Projector Offload (`mmproj_offload`)
When using multimodal models, the vision projector weights (`mmproj`) are processed during the image-ingestion phase. In a T4 container:
- Set `mmproj_offload = False` to prevent the vision projector from taking too much GPU memory. This moves projector processing to system RAM, keeping VRAM free for model weights.
