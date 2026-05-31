import base64
import requests
from typing import Dict, Any, Optional

def test_models_endpoint(base_url: str) -> dict:
    """
    Calls GET /v1/models on the server.
    Returns the JSON dictionary response.
    """
    url = f"{base_url.rstrip('/')}/v1/models"
    print(f"Testing /v1/models endpoint: {url}")
    
    response = requests.get(url, timeout=10)
    response.raise_for_status()
    data = response.json()
    
    print("Models discovery check passed:")
    models = data.get("data", [])
    for m in models:
        print(f"  - Model ID: {m.get('id')} (Created: {m.get('created')})")
        
    return data


def test_chat_completion(base_url: str, model: str) -> str:
    """
    Calls POST /v1/chat/completions with a simple greeting prompt.
    Returns the text of the generated response.
    """
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    print(f"Testing chat completion: {url}")
    
    payload = {
        "model": model,
        "messages": [
            {"role": "user", "content": "Hello! Please reply in exactly three words."}
        ],
        "temperature": 0.2,
        "max_tokens": 15
    }
    
    response = requests.post(url, json=payload, timeout=15)
    response.raise_for_status()
    data = response.json()
    
    choices = data.get("choices", [])
    if choices:
        reply = choices[0].get("message", {}).get("content", "").strip()
        print(f"Chat completion check passed. Response:\n  \"{reply}\"")
        return reply
    else:
        raise ValueError("Invalid response structure: 'choices' list is empty.")


def generate_tiny_bmp() -> bytes:
    """
    Generates a tiny 1x1 red pixel BMP file in memory as raw bytes.
    Avoids introducing large library dependencies like PIL/Pillow or OpenCV.
    """
    # 1x1 Pixel 24-bit BMP raw data array
    return (
        b'BM'           # Signature
        b'6\x00\x00\x00' # File Size (54 bytes)
        b'\x00\x00'     # Reserved
        b'\x00\x00'     # Reserved
        b'6\x00\x00\x00' # Pixel data offset (54 bytes)
        b'(\x00\x00\x00' # Header Size (40 bytes)
        b'\x01\x00\x00\x00' # Width (1 pixel)
        b'\x01\x00\x00\x00' # Height (1 pixel)
        b'\x01\x00'     # Color Planes (1)
        b'\x18\x00'     # Bits per pixel (24 bits)
        b'\x00\x00\x00\x00' # Compression (None)
        b'\x00\x00\x00\x00' # Image Size (None)
        b'\x00\x00\x00\x00' # X pixels per meter (None)
        b'\x00\x00\x00\x00' # Y pixels per meter (None)
        b'\x00\x00\x00\x00' # Colors in color table (None)
        b'\x00\x00\x00\x00' # Important colors (None)
        b'\x00\x00\xff' # Pixel Color Data (BGR format: Blue=0, Green=0, Red=255)
        b'\x00'         # Padding to 4-byte boundary
    )


def test_vision_completion(base_url: str, model: str, image_path: Optional[str] = None) -> str:
    """
    Performs a multimodal vision inference test using `/v1/chat/completions`.
    If no image_path is supplied, generates a tiny base64-encoded 1x1 red BMP.
    Catches exceptions gracefully to prevent interrupting text pipeline states.
    """
    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    print(f"Testing vision completion: {url}")
    
    try:
        # Load image bytes and convert to base64
        if image_path:
            with open(image_path, "rb") as f:
                img_bytes = f.read()
            mime_type = "image/png" if image_path.endswith(".png") else "image/jpeg"
        else:
            img_bytes = generate_tiny_bmp()
            mime_type = "image/bmp"

        base64_img = base64.b64encode(img_bytes).decode("utf-8")
        data_uri = f"data:{mime_type};base64,{base64_img}"

        # Construct OpenAI-compatible multimodal payload
        payload = {
            "model": model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Describe the main color of this image in one word."},
                        {
                            "type": "image_url",
                            "image_url": {"url": data_uri}
                        }
                    ]
                }
            ],
            "temperature": 0.1,
            "max_tokens": 15
        }

        # Send request
        response = requests.post(url, json=payload, timeout=20)
        response.raise_for_status()
        data = response.json()
        
        choices = data.get("choices", [])
        if choices:
            reply = choices[0].get("message", {}).get("content", "").strip()
            print(f"Vision inference check passed. Model response:\n  \"{reply}\"")
            return reply
        else:
            raise ValueError("Vision response list 'choices' is empty.")
            
    except Exception as e:
        print(
            f"\n[VISION TEST WARNING] Multimodal inference test failed: {e}\n"
            f"  Common reasons: model/mmproj mismatched architecture, model-specific crash, or out of VRAM.\n"
            f"  This warning is non-blocking. Text completion capabilities may still operate normally.\n"
        )
        return f"Vision Test Failed: {e}"
