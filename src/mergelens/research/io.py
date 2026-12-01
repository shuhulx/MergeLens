"""Validate scoped, digest-bound experimental artifacts before numeric work."""

import hashlib
import re
from pathlib import Path

from mergelens.bundle import _read


def json_object(path: Path, schema: str) -> dict:
    doc, _ = _read(path)
    if doc.get("schema_version") != schema:
        raise ValueError(f"Expected schema {schema}")
    return doc


def pinned_path(root: Path, entry: dict) -> Path:
    local = Path(entry["file"])
    path = (root / local).resolve()
    if local.is_absolute() or ".." in local.parts or not path.is_relative_to(root.resolve()):
        raise ValueError("Artifact must be a relative path inside the study directory")
    if not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"]):
        raise ValueError("Invalid artifact sha256")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != entry["sha256"]:
        raise ValueError(f"SHA-256 mismatch for {local}")
    return path


def text_fields(doc: dict, fields: tuple[str, ...]) -> None:
    for field in fields:
        if not isinstance(doc.get(field), str) or not doc[field].strip():
            raise ValueError(f"Missing nonempty field {field}")
