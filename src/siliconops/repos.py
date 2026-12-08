"""Read-only and controlled-write access to server-configured repositories.

All git invocations use fixed argument arrays (no shell). Revisions must resolve to a commit
reachable from an allowed ref; paths are validated to stay inside the repository. Patched
revisions are written as new commits under refs/siliconops/ and never move existing branches.
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Iterator

from siliconops.settings import app_config, resolve, settings

SHA_RE = re.compile(r"^[0-9a-f]{40}$")
REF_RE = re.compile(r"^[A-Za-z0-9._/\-]{1,200}$")
MAX_DIFF_BYTES = 60_000
MAX_FILE_BYTES = 200_000
GIT_ENV = {"GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_SYSTEM": "/dev/null", "GIT_TERMINAL_PROMPT": "0", "LC_ALL": "C"}
BOT = {"GIT_AUTHOR_NAME": "SiliconOps", "GIT_AUTHOR_EMAIL": "siliconops@localhost",
       "GIT_COMMITTER_NAME": "SiliconOps", "GIT_COMMITTER_EMAIL": "siliconops@localhost"}


class RepoError(Exception):
    pass


@dataclass(frozen=True)
class Repo:
    project_id: str
    git_dir: Path
    allowed_refs: tuple[str, ...]

    # ------------------------------------------------------------------ plumbing
    def _git(self, *args: str, input_bytes: bytes | None = None, env_extra: dict | None = None, check: bool = True,
             timeout: float = 60) -> subprocess.CompletedProcess:
        env = {**os.environ, **GIT_ENV, **(env_extra or {})}
        r = subprocess.run(["git", f"--git-dir={self.git_dir}", *args], input=input_bytes, capture_output=True, env=env, timeout=timeout)
        if check and r.returncode != 0:
            raise RepoError(f"git {args[0]} failed: {r.stderr.decode(errors='replace').strip()[:400]}")
        return r

    # ------------------------------------------------------------------ revisions
    def resolve_ref(self, ref: str) -> str:
        """Resolve a branch name, allowed ref or full SHA to a commit that is reachable from an allowed ref."""
        if not REF_RE.match(ref or "") or ".." in ref or ref.startswith(("-", "/")) or ref.endswith("/"):
            raise RepoError(f"invalid ref {ref!r}")
        if SHA_RE.match(ref):
            sha = ref
        else:
            full = ref if ref.startswith("refs/") else f"refs/heads/{ref}"
            if not any(full.startswith(p) for p in self.allowed_refs):
                raise RepoError(f"ref {ref!r} is outside the allowed refs")
            r = self._git("rev-parse", "--verify", "--quiet", f"{full}^{{commit}}", check=False)
            if r.returncode != 0:
                raise RepoError(f"unknown ref {ref!r}")
            sha = r.stdout.decode().strip()
        if not self.is_reachable(sha):
            raise RepoError(f"commit {sha[:12]} is not reachable from an allowed ref")
        return sha

    def is_reachable(self, sha: str) -> bool:
        if not SHA_RE.match(sha):
            return False
        if self._git("cat-file", "-e", f"{sha}^{{commit}}", check=False).returncode != 0:
            return False
        refs = self._git("for-each-ref", "--format=%(refname)", *self.allowed_refs).stdout.decode().split()
        for ref in refs:
            if self._git("merge-base", "--is-ancestor", sha, ref, check=False).returncode == 0:
                return True
        return False

    def commit_info(self, sha: str) -> dict:
        out = self._git("show", "-s", "--format=%H%x00%an%x00%aI%x00%s", sha).stdout.decode().strip()
        h, author, date, subject = out.split("\x00")
        return {"commit": h, "author": author, "date": date, "subject": subject}

    # ------------------------------------------------------------------ reading
    @staticmethod
    def check_path(path: str) -> str:
        p = PurePosixPath(path)
        if not path or p.is_absolute() or ".." in p.parts or path.startswith("-") or "\x00" in path:
            raise RepoError(f"invalid repository path {path!r}")
        return str(p)

    def list_files(self, sha: str) -> list[str]:
        return self._git("ls-tree", "-r", "--name-only", sha).stdout.decode().splitlines()

    def read_file(self, sha: str, path: str) -> bytes:
        path = self.check_path(path)
        r = self._git("show", f"{sha}:{path}", check=False)
        if r.returncode != 0:
            raise RepoError(f"{path} does not exist at {sha[:12]}")
        return r.stdout[:MAX_FILE_BYTES]

    def diff(self, base: str, candidate: str, paths: list[str] | None = None, context: int = 3) -> dict:
        paths = [self.check_path(p) for p in (paths or [])]
        stat = self._git("diff", "--numstat", base, candidate, "--", *paths).stdout.decode().splitlines()
        files = []
        for line in stat:
            a, d, name = line.split("\t", 2)
            files.append({"path": name, "added": int(a) if a.isdigit() else None, "deleted": int(d) if d.isdigit() else None})
        text = self._git("diff", f"-U{context}", "--no-color", base, candidate, "--", *paths).stdout
        truncated = len(text) > MAX_DIFF_BYTES
        return {"base": base, "candidate": candidate, "files": files, "diff": text[:MAX_DIFF_BYTES].decode(errors="replace"),
                "truncated": truncated, "diff_bytes": len(text)}

    def grep(self, sha: str, pattern: str, max_results: int = 30) -> list[dict]:
        if not pattern or len(pattern) > 200:
            raise RepoError("search pattern must be 1-200 characters")
        r = self._git("grep", "-n", "-I", "-i", "--fixed-strings", "-e", pattern, sha, "--", check=False)
        hits = []
        for line in r.stdout.decode(errors="replace").splitlines():
            parts = line.split(":", 3)          # <sha>:<path>:<line>:<text>
            if len(parts) == 4:
                hits.append({"path": parts[1], "line": int(parts[2]), "text": parts[3].strip()[:240]})
            if len(hits) >= max_results:
                break
        return hits

    # ------------------------------------------------------------------ checkouts
    def export(self, sha: str) -> Path:
        """Immutable source tree for a commit (no .git), shared by all jobs on that revision."""
        if not SHA_RE.match(sha):
            raise RepoError("export needs a full commit SHA")
        dest = settings().var / "checkouts" / self.project_id / sha
        if (dest / ".complete").exists():
            return dest
        tmp = Path(tempfile.mkdtemp(dir=dest.parent if dest.parent.exists() else _mk(dest.parent)))
        archive = self._git("archive", "--format=tar", sha, timeout=120).stdout
        subprocess.run(["tar", "-x", "-C", str(tmp)], input=archive, check=True)
        (tmp / ".complete").write_text(sha)
        for root, dirs, files in os.walk(tmp):
            for name in dirs:
                os.chmod(os.path.join(root, name), 0o755)
            for name in files:
                os.chmod(os.path.join(root, name), 0o644)
        try:
            tmp.rename(dest)
        except OSError:                          # another worker finished first: keep theirs
            shutil.rmtree(tmp, ignore_errors=True)
        return dest

    # ------------------------------------------------------------------ patches
    @staticmethod
    def diff_hash(diff: str) -> str:
        return hashlib.sha256(diff.encode()).hexdigest()

    def check_patch(self, base: str, diff: str) -> dict:
        """Validate that a unified diff applies cleanly to `base` and that changed Python files still parse.

        Uses a throwaway index; no ref or branch is written (git may store unreferenced blobs)."""
        if not diff.strip():
            raise RepoError("empty diff")
        if len(diff.encode()) > MAX_DIFF_BYTES:
            raise RepoError("diff too large")
        files = sorted(set(re.findall(r"^\+\+\+ b/(\S+)", diff, re.M)) | set(re.findall(r"^--- a/(\S+)", diff, re.M)))
        if not files:
            raise RepoError("diff has no file headers (expected '--- a/<path>' / '+++ b/<path>')")
        for f in files:
            self.check_path(f)
            if f.startswith(".git"):
                raise RepoError("diff may not touch git metadata")
        with self._scratch_index(base) as env:
            r = self._git("apply", "--cached", "--recount", "-", input_bytes=diff.encode(), env_extra=env, check=False)
            if r.returncode != 0:
                raise RepoError("patch does not apply to base: " + r.stderr.decode(errors="replace").strip()[:500])
            for f in files:
                if f.endswith(".py"):
                    shown = self._git("show", f":{f}", env_extra=env, check=False)
                    if shown.returncode == 0:
                        _check_python(f, shown.stdout)
        return {"files": files, "diff_sha256": self.diff_hash(diff)}

    def apply_patch(self, base: str, diff: str, ref_name: str, message: str) -> str:
        """Commit `diff` on top of `base` as refs/siliconops/<ref_name>. Idempotent per ref name."""
        ref = f"refs/siliconops/{ref_name}"
        existing = self._git("rev-parse", "--verify", "--quiet", ref, check=False)
        if existing.returncode == 0:
            return existing.stdout.decode().strip()
        with self._scratch_index(base) as env:
            self._git("apply", "--cached", "--recount", "-", input_bytes=diff.encode(), env_extra=env)
            tree = self._git("write-tree", env_extra=env).stdout.decode().strip()
        commit = self._git("commit-tree", tree, "-p", base, "-m", message,
                           env_extra={**BOT, "GIT_AUTHOR_DATE": "2026-01-01T00:00:00+00:00",
                                      "GIT_COMMITTER_DATE": "2026-01-01T00:00:00+00:00"}).stdout.decode().strip()
        # create-only update: if a concurrent attempt created it first, keep theirs
        r = self._git("update-ref", ref, commit, "0" * 40, check=False)
        if r.returncode != 0:
            return self._git("rev-parse", "--verify", ref).stdout.decode().strip()
        return commit

    @contextmanager
    def _scratch_index(self, base: str) -> Iterator[dict]:
        """A private index file holding `base`'s tree, so patches are applied without a worktree."""
        tmp = tempfile.mkdtemp(prefix="sops-index-")
        env = {"GIT_INDEX_FILE": os.path.join(tmp, "index")}
        try:
            self._git("read-tree", base, env_extra=env)
            yield env
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


def _check_python(path: str, source: bytes) -> None:
    """Reject a patch whose resulting Python file does not parse (compile only, never executed)."""
    try:
        compile(source, path, "exec", dont_inherit=True)
    except SyntaxError as e:
        line = (e.text or "").rstrip()[:160]
        raise RepoError(f"patched {path} does not parse: line {e.lineno}: {e.msg}: {line!r}. Send plain Python source "
                        "with real newlines and ASCII quotes.") from e
    except ValueError as e:  # e.g. null bytes
        raise RepoError(f"patched {path} does not parse: {e}") from e


def _mk(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def repo_for(project_id: str) -> Repo:
    cfg = app_config().project(project_id)
    return Repo(project_id, resolve(cfg.repo), tuple(cfg.allowed_refs))
