# Kaggle Dataset Folder Structure

When importing model GGUFs, multimodal projectors, or custom compiled binaries directly from Kaggle datasets, structure your dataset directories as shown below to ensure the auto-scanning algorithms can resolve them correctly.

---

## 1. Single GGUF Model Dataset
If you are attaching a dataset containing just the model weights:

```text
/kaggle/input/my-llama-3-dataset/
└── Meta-Llama-3-8B-Instruct.Q4_K_M.gguf
```

* **Action**: Set `MODEL_SOURCE = "kaggle_dataset"` and the scanner will locate this file.

---

## 2. Multimodal Vision Model Dataset
If you are attaching a multimodal model containing both the text LLM and its vision projector:

```text
/kaggle/input/my-vision-model/
├── Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf
└── qwen2.5_vl_7b_instruct-mmproj-f16.gguf
```

> [!NOTE]
> Keep the projector and the GGUF model inside the **same subfolder**. The runner's asset pairing engine prioritizes MMProj files located in the exact same directory as the resolved main model to prevent mismatched architecture crashes.

---

## 3. Custom prebuilt Binaries Dataset
If you have a customized or specific compiled version of `llama.cpp` for special platforms:

```text
/kaggle/input/my-custom-llamacpp-build/
├── llama-server
├── llama-cli
├── libggml.so
└── libllama.so
```

* **Action**: Set `PREBUILT_SOURCE = "kaggle_dataset"`. The scanner recursively searches for `llama-server`, sets executable permissions (`chmod +x`), and automatically appends the parent folder directory to `LD_LIBRARY_PATH` so the compiler's shared objects (`.so`) resolve without loading errors.
