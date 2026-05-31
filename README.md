# Universal Kaggle/Colab llama.cpp Backend Runner

Backend runner untuk serving GGUF LLM melalui `llama.cpp` di Kaggle dan Google Colab.

## Quick Start: Kaggle

Buka `notebooks/kaggle_runner.ipynb` dan jalankan 5 cell:

1. Setup repository dan runtime.
2. Resolve prebuilt `llama.cpp`.
3. Resolve model GGUF dan optional mmproj.
4. Start `llama-server`, test `/health`, `/v1/models`, dan chat.
5. Start Cloudflare atau ngrok tunnel.

## Quick Start: Colab

Buka `notebooks/colab_runner.ipynb`. Notebook Colab memakai `#@param` form-style configuration.

## App connection

Setelah tunnel start:

```text
OpenAI Base URL:
https://xxxxx.trycloudflare.com/v1

Completion URL:
https://xxxxx.trycloudflare.com/v1/chat/completions

Model URL:
https://xxxxx.trycloudflare.com/v1/models

Model ID:
local

API Key:
local
```

## Vision/mmproj

Vision optional dan non-blocking. Startup utama tidak pernah mengirim image request otomatis. Jalankan optional vision test hanya setelah text dan `/v1/models` stabil.

Known note: Gemma 4 multimodal dapat load `mmproj` dan menampilkan `multimodal` di `/v1/models`, tetapi image inference dapat crash di sebagian build `llama.cpp` CUDA. Untuk Gemma 4, pakai text-only kecuali vision test berhasil.

## Tunnel choice

Cloudflare Tunnel direkomendasikan untuk mobile app tests. Ngrok tetap didukung tetapi bisa diblokir Private DNS/adblock atau butuh header browser-warning di sebagian mobile client.
