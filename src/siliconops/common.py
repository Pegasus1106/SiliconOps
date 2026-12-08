"""Small shared helpers: ids, time, hashing, durable events, artifacts."""
from __future__ import annotations

import hashlib
import json
import secrets
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy.orm import Session

from siliconops.db.models import Artifact, Event
from siliconops.settings import settings


def new_id(prefix: str) -> str:
    return f"{prefix}_{secrets.token_hex(8)}"


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stable_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def emit(s: Session, investigation_id: str, type_: str, **data) -> None:
    s.add(Event(investigation_id=investigation_id, type=type_, data=data))


def artifacts_root() -> Path:
    p = settings().var / "artifacts"
    p.mkdir(parents=True, exist_ok=True)
    return p


def store_artifact(s: Session, *, project_id: str, investigation_id: str | None, kind: str, rel_path: str,
                   content: bytes | None = None, source: Path | None = None, media_type: str = "application/octet-stream",
                   artifact_id: str | None = None) -> Artifact:
    """Write (or adopt) a file under var/artifacts and record its hash. Idempotent by artifact_id."""
    if artifact_id:
        existing = s.get(Artifact, artifact_id)
        if existing:
            return existing
    dest = artifacts_root() / rel_path
    dest.parent.mkdir(parents=True, exist_ok=True)
    if content is not None:
        dest.write_bytes(content)
    elif source is not None and source.resolve() != dest.resolve():
        dest.write_bytes(source.read_bytes())
    a = Artifact(id=artifact_id or new_id("art"), project_id=project_id, investigation_id=investigation_id, kind=kind,
                 path=rel_path, sha256=sha256_file(dest), size=dest.stat().st_size, media_type=media_type)
    s.add(a)
    s.flush()
    return a


def artifact_path(a: Artifact) -> Path:
    return artifacts_root() / a.path
