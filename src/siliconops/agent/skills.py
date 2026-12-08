"""Versioned investigation procedures (skills/<name>/SKILL.md with YAML front matter)."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import yaml

from siliconops.settings import settings


@dataclass(frozen=True)
class Skill:
    name: str
    version: str
    description: str
    triggers: tuple[str, ...]
    allowed_tools: tuple[str, ...]
    required_evidence: tuple[str, ...]
    verification_profiles: tuple[str, ...]
    body: str
    sha256: str


def _parse(path: Path) -> Skill:
    raw = path.read_text()
    m = re.match(r"^---\n(.*?)\n---\n(.*)$", raw, re.S)
    if not m:
        raise ValueError(f"{path}: missing YAML front matter")
    meta = yaml.safe_load(m.group(1))
    req = [next(iter(x.values())) if isinstance(x, dict) else str(x) for x in meta.get("required_evidence", [])]
    return Skill(meta["name"], str(meta["version"]), meta["description"], tuple(meta.get("triggers", [])),
                 tuple(meta["allowed_tools"]), tuple(req), tuple(meta.get("verification_profiles", [])), m.group(2).strip(),
                 hashlib.sha256(raw.encode()).hexdigest())


def load_skills(root: Path | None = None) -> dict[str, Skill]:
    root = root or settings().root / "skills"
    return {s.name: s for s in (_parse(p) for p in sorted(root.glob("*/SKILL.md")))}


def select_skill(symptom: str, requested: str | None = None, skills: dict[str, Skill] | None = None) -> Skill:
    skills = skills or load_skills()
    if requested:
        if requested not in skills:
            raise KeyError(f"unknown skill {requested!r}; available: {sorted(skills)}")
        return skills[requested]
    words = re.findall(r"[a-z/]+", symptom.lower())
    scores = {name: sum(1 for w in words if w in sk.triggers) for name, sk in skills.items()}
    best = max(scores, key=lambda n: (scores[n], n == "investigate-correctness-failure"))
    return skills[best]
