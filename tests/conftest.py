"""Test setup: a dedicated PostgreSQL database (siliconops_test) on the compose Postgres,
recreated per session from the Alembic migrations, plus a copy of the fixture repository."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
TEST_DB = "siliconops_test"
ADMIN_URL = "postgresql+psycopg://siliconops:siliconops-dev@127.0.0.1:55432/siliconops"
os.environ["SILICONOPS_DATABASE_URL"] = ADMIN_URL.rsplit("/", 1)[0] + f"/{TEST_DB}"
os.environ.setdefault("SILICONOPS_TOOL_TRANSPORT", "inproc")
os.environ.setdefault("SILICONOPS_INTERNAL_TOKEN", "test-internal-token")


def _db_available() -> bool:
    try:
        import psycopg

        psycopg.connect("postgresql://siliconops:siliconops-dev@127.0.0.1:55432/siliconops", connect_timeout=2).close()
        return True
    except Exception:  # noqa: BLE001
        return False


@pytest.fixture(scope="session")
def db():
    if not _db_available():
        pytest.skip("PostgreSQL from deploy/compose.yaml is not running")
    import psycopg

    with psycopg.connect("postgresql://siliconops:siliconops-dev@127.0.0.1:55432/siliconops", autocommit=True) as c:
        c.execute(f"DROP DATABASE IF EXISTS {TEST_DB} WITH (FORCE)")
        c.execute(f"CREATE DATABASE {TEST_DB}")
    r = subprocess.run([str(ROOT / ".venv/bin/alembic"), "upgrade", "head"], cwd=ROOT, env=os.environ.copy(), capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    yield
    from siliconops.db.session import engine

    engine().dispose()


@pytest.fixture(scope="session")
def fixture_repo():
    repo = ROOT / "var" / "repos" / "inferlab.git"
    if not repo.exists():
        subprocess.run([str(ROOT / ".venv/bin/python"), str(ROOT / "fixtures/build_repos.py")], check=True)
    return repo


@pytest.fixture
def s(db):
    from siliconops.db.session import session_scope

    with session_scope() as sess:
        yield sess


@pytest.fixture
def investigation(s, fixture_repo):
    """A fresh investigation row on main -> release/1.3-loader."""
    from siliconops.common import new_id
    from siliconops.db.models import Investigation
    from siliconops.repos import repo_for
    from siliconops.settings import app_config

    r = repo_for("inferlab")
    inv = Investigation(id=new_id("inv"), project_id="inferlab", idempotency_key=new_id("k"), requester="tester",
                        symptom="Throughput dropped between main and release/1.3-loader", base_ref="main",
                        candidate_ref="release/1.3-loader", base_commit=r.resolve_ref("main"),
                        candidate_commit=r.resolve_ref("release/1.3-loader"), permitted_profiles=["smoke", "throughput", "correctness"],
                        budget=app_config().budgets.default_investigation.model_dump(), status="diagnosing",
                        skill_name="investigate-throughput-regression", skill_version="1.0.0", workflow_id="wf", hypotheses=[],
                        pinned={"environment": {"runner_image_id": "sha256:test", "cpus": 2.0, "memory_mb": 3072,
                                                "tolerance": {"atol": 1e-4, "rtol": 1e-3}}})
    s.add(inv)
    s.commit()
    return inv
