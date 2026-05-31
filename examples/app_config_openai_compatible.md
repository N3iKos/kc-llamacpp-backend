# Third-Party App Integration Guide

Our Universal Kaggle/Colab runner exposes a fully compliant, production-grade OpenAI-compatible API interface. This enables seamless connection of GGUF models running in temporary notebook cloud instances to popular consumer wrappers.

---

## 1. Application Configurations

When connecting a client app, configure the API settings as follows:

| Field | Configuration Value | Description |
| :--- | :--- | :--- |
| **API Provider** | `OpenAI` or `OpenAI Compatible` | Interface selection type |
| **Base URL** | `https://[tunnel-subdomain]/v1` | Your active public URL (include `/v1` suffix) |
| **Model ID** | `local` | Default alias model name (mandatory) |
| **API Key** | `local` (or your configured `api_key` parameter) | Authentication key bypass |

> [!IMPORTANT]
> Make sure to include the `/v1` suffix in the Base URL. Without `/v1`, requests to endpoints like `/v1/chat/completions` will fail with HTTP 404 status.

---

## 2. API Endpoint Layout

The following OpenAI REST resources are fully simulated:

- **Models List**: `GET https://[tunnel-subdomain]/v1/models`
- **Chat Completion**: `POST https://[tunnel-subdomain]/v1/chat/completions`
- **Health Check**: `GET https://[tunnel-subdomain]/health`

---

## 3. Client Code Integrations

### Python OpenAI SDK
```python
from openai import OpenAI

# Initialize the client pointing to your active cloud tunnel
client = OpenAI(
    base_url="https://xxxx.trycloudflare.com/v1",
    api_key="local"
)

response = client.chat.completions.create(
    model="local",
    messages=[
        {"role": "user", "content": "What is the speed of light?"}
    ],
    temperature=0.7
)

print(response.choices[0].message.content)
```

### cURL CLI Verification
```bash
curl -X POST https://xxxx.trycloudflare.com/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer local" \
  -d '{
    "model": "local",
    "messages": [{"role": "user", "content": "Explain gravity in 5 words."}],
    "temperature": 0.2
  }'
```
