from __future__ import annotations
import base64
from pathlib import Path
import requests
from .utils import clean_model_text, read_state

def _headers(api_key=''):
    h={'Content-Type':'application/json'}
    if api_key: h['Authorization']=f'Bearer {api_key}'
    return h

def _base(base_url=None):
    if base_url: return base_url.rstrip('/')
    port=int(read_state().get('port',8080)); return f'http://127.0.0.1:{port}/v1'

def test_models_endpoint(base_url=None, model='local', api_key=''):
    r=requests.get(_base(base_url)+'/models', headers=_headers(api_key), timeout=30)
    print('GET /v1/models:', r.status_code); print(r.text[:3000]); r.raise_for_status(); return r.json()

def test_chat_completion(base_url=None, model=None, prompt='Say hello in one short sentence.', api_key='', max_tokens=64):
    s=read_state(); model=model or s.get('model_alias','local')
    payload={'model':model,'messages':[{'role':'user','content':prompt}],'max_tokens':max_tokens,'temperature':0.7}
    r=requests.post(_base(base_url)+'/chat/completions', json=payload, headers=_headers(api_key), timeout=180)
    print('POST /v1/chat/completions:', r.status_code); print(r.text[:3000]); r.raise_for_status()
    d=r.json(); msg=d.get('choices',[{}])[0].get('message',{})
    raw=d.get('__verbose',{}).get('content') or msg.get('content') or msg.get('reasoning_content') or ''
    out=clean_model_text(raw); print('\n===== CLEAN TEXT ====='); print(out); return out

def _image_url(image_path=None):
    if image_path:
        p=Path(image_path); mime='image/png' if p.suffix.lower()=='.png' else 'image/jpeg'; data=p.read_bytes()
    else:
        mime='image/png'; data=base64.b64decode('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/p94AAAAASUVORK5CYII=')
    return f'data:{mime};base64,'+base64.b64encode(data).decode()

def test_vision_completion(base_url=None, model=None, image_path=None, prompt='Describe this image briefly.', api_key='', max_tokens=128):
    s=read_state(); model=model or s.get('model_alias','local')
    payload={'model':model,'messages':[{'role':'user','content':[{'type':'text','text':prompt},{'type':'image_url','image_url':{'url':_image_url(image_path)}}]}],'max_tokens':max_tokens,'temperature':0.2}
    r=requests.post(_base(base_url)+'/chat/completions', json=payload, headers=_headers(api_key), timeout=240)
    print('POST vision:', r.status_code); print(r.text[:3000]); r.raise_for_status()
    d=r.json(); msg=d.get('choices',[{}])[0].get('message',{})
    raw=d.get('__verbose',{}).get('content') or msg.get('content') or msg.get('reasoning_content') or ''
    out=clean_model_text(raw); print('\n===== CLEAN VISION TEXT ====='); print(out); return out
