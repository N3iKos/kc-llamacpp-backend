# Model notes

Gemma 4:
- Recommended text-only until llama.cpp CUDA multimodal path is stable.
- `/v1/models` may show multimodal when mmproj loads, but image inference may still crash.

Gemma 3 / Qwen2.5-VL / SmolVLM:
- Better first candidates for multimodal experiments.

Any model:
- GGUF model and mmproj must match.
