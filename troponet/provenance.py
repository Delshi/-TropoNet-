"""Hashes of this standalone package, independent of the outer research tree."""
import hashlib
import json
from pathlib import Path


def inventory(root=None):
    package = Path(__file__).resolve().parent if root is None else Path(root).resolve() / "troponet"
    root = package.parent
    paths = sorted(package.rglob("*.py"))
    files = {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    return {"files_sha256": files,
            "source_sha256": hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()}


def source_inventory():
    return inventory()
