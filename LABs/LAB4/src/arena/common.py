import hashlib
import json
from pathlib import Path

PROTOCOL = "lab4-kitchen-v1"

def canonical(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()

def digest(x):
    return hashlib.sha256(canonical(x)).hexdigest()

def write_json(path,x):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_bytes(json.dumps(x,indent=2,ensure_ascii=False).encode())
    tmp.replace(path)

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))

def hash_directory(path):
    path=Path(path).resolve()
    h=hashlib.sha256()
    for f in sorted(path.rglob("*")):
        if f.is_symlink():
            raise ValueError("Submission symlinks are not accepted")
        if f.is_file() and "__pycache__" not in f.parts:
            h.update(f.relative_to(path).as_posix().encode()+b"\0")
            h.update(f.read_bytes())
    return h.hexdigest()
