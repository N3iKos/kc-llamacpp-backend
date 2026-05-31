from __future__ import annotations
import json, os, re, shutil, subprocess, time
from pathlib import Path
from typing import Any, Iterable

def runtime_root() -> Path:
    if Path('/kaggle/working').exists(): return Path('/kaggle/working')
    if Path('/content').exists(): return Path('/content')
    return Path.cwd()

def state_path(root: Path | None = None) -> Path:
    return (root or runtime_root()) / 'runtime_state.json'

def read_state(root: Path | None = None) -> dict[str, Any]:
    p = state_path(root)
    try: return json.loads(p.read_text(encoding='utf-8')) if p.exists() else {}
    except Exception: return {}

def write_state(root: Path | None = None, **updates: Any) -> dict[str, Any]:
    s = read_state(root)
    for k,v in updates.items(): s[k] = str(v) if isinstance(v, Path) else v
    p = state_path(root); p.write_text(json.dumps(s, indent=2, sort_keys=True), encoding='utf-8'); return s

def ensure_dir(p: str | Path) -> Path:
    p = Path(p); p.mkdir(parents=True, exist_ok=True); return p

def chmod_exec(p: str | Path) -> None:
    p = Path(p); p.chmod(p.stat().st_mode | 0o111)

def tail(p: str | Path, n: int = 100) -> str:
    p = Path(p)
    if not p.exists(): return ''
    return '\n'.join(p.read_text(encoding='utf-8', errors='replace').splitlines()[-n:])

def shell(cmd: str, check: bool = False): return subprocess.run(['bash','-lc',cmd], check=check, text=True)

def kill_pidfile(pidfile: str | Path):
    p = Path(pidfile)
    if not p.exists(): return
    try:
        pid = int(p.read_text().strip()); shell(f'kill {pid} 2>/dev/null || true'); time.sleep(2)
    except Exception: pass
    p.unlink(missing_ok=True)

def find_first(bases: Iterable[str | Path], names: str | Iterable[str]) -> Path | None:
    if isinstance(names, str): names=[names]
    for base in bases:
        b=Path(base)
        if not b.exists(): continue
        for name in names:
            for p in b.rglob(name):
                if p.is_file(): return p
    return None

def scan_files(bases: Iterable[str | Path], pattern: str) -> list[Path]:
    out=[]
    for base in bases:
        b=Path(base)
        if b.exists(): out += [p for p in b.rglob(pattern) if p.is_file()]
    return sorted(set(out), key=lambda p: str(p))

def file_size_gib(path: str | Path) -> float: return Path(path).stat().st_size / 1024**3

def clean_model_text(text: str) -> str:
    if not text: return ''
    for m in ['<|channel>thought','<|channel>final','<channel|>','<|turn>']: text=text.replace(m,'')
    return re.sub(r'<\|.*?\|>', '', text).strip()

def token_preview(token: str) -> str:
    token=(token or '').strip()
    return f'{token[:6]}...{token[-4:]} len={len(token)}' if len(token)>12 else f'<too-short len={len(token)}>'

def get_secret_or_env(name: str) -> str:
    v=os.environ.get(name,'').strip()
    if v: return v
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore
        return UserSecretsClient().get_secret(name).strip()
    except Exception as e:
        raise RuntimeError(f"Secret/env {name!r} tidak tersedia. Di Kaggle, buat secret dan centang/attach ke notebook.") from e
