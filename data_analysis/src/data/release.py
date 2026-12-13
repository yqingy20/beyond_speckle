"""Fail before modifying any file protected by an existing training freeze."""

import hashlib
import json
from pathlib import Path


def _digest_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def preflight_release(root, planned_sources=None):
    root = Path(root).resolve()
    freeze_path = root / "data/metadata/freeze_v1.json"
    if not freeze_path.exists():
        return {"status": "new_release"}
    freeze = json.loads(freeze_path.read_text())
    for relative, expected in freeze["files"].items():
        target = (root / relative).resolve()
        if not target.is_relative_to(root) or not target.is_file() or _digest_file(target) != expected:
            raise ValueError(f"Frozen release is already inconsistent: {relative}")
    for relative, source in (planned_sources or {}).items():
        expected = freeze["files"].get(relative)
        if expected is not None and hashlib.sha256(source.encode("utf-8")).hexdigest() != expected:
            raise ValueError(f"Notebook would change a frozen interface before export: {relative}")
    return {"status": "existing_release_verified", "files": len(freeze["files"])}


def write_release_text(root, path, text):
    root = Path(root).resolve()
    path = Path(path).resolve()
    if not path.is_relative_to(root):
        raise ValueError("Output must remain within the project")
    freeze_path = root / "data/metadata/freeze_v1.json"
    if freeze_path.exists():
        freeze = json.loads(freeze_path.read_text())
        relative = path.relative_to(root).as_posix()
        expected = freeze["files"].get(relative)
        if expected is not None:
            if not path.is_file() or _digest_file(path) != expected:
                raise ValueError(f"Frozen asset is already inconsistent: {relative}")
            if hashlib.sha256(text.encode("utf-8")).hexdigest() != expected:
                raise ValueError(f"Refusing to change frozen release asset: {relative}")
    if path.exists() and path.read_text(encoding="utf-8") == text:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
