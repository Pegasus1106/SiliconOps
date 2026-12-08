"""Build the fixture repository that SiliconOps investigates.

    python fixtures/build_repos.py            # -> var/repos/inferlab.git

Creates a bare git repository with a known-good `main` and three release branches, each
carrying one realistic regression alongside unrelated changes. Author and commit dates are
fixed, so the commit SHAs are identical on every machine.

Ground truth for each branch lives in evals/ (never inside the repository the agent can read).
Commit messages describe what a developer intended, not the defect.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "fixtures" / "inferlab"
DEST = ROOT / "var" / "repos" / "inferlab.git"

AUTHOR = {"GIT_AUTHOR_NAME": "Inferlab Dev", "GIT_AUTHOR_EMAIL": "dev@inferlab.example",
          "GIT_COMMITTER_NAME": "Inferlab Dev", "GIT_COMMITTER_EMAIL": "dev@inferlab.example"}


def git(cwd: Path, *args: str, date: str | None = None) -> str:
    env = {**os.environ, **AUTHOR, "GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_SYSTEM": "/dev/null"}
    if date:
        env.update(GIT_AUTHOR_DATE=date, GIT_COMMITTER_DATE=date)
    r = subprocess.run(["git", *args], cwd=cwd, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"git {' '.join(args)} failed: {r.stderr}")
    return r.stdout.strip()


def edit(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    if old not in text:
        raise SystemExit(f"fixture edit failed: {old[:60]!r} not found in {path}")
    path.write_text(text.replace(old, new, 1))


def commit(work: Path, message: str, date: str) -> str:
    git(work, "add", "-A")
    git(work, "commit", "-q", "-m", message, date=date)
    return git(work, "rev-parse", "HEAD")


def main() -> int:
    if DEST.exists():
        shutil.rmtree(DEST)
    DEST.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        work = Path(td) / "inferlab"
        shutil.copytree(SRC, work, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "out"))
        git(work, "init", "-q", "-b", "main")

        # 1. initial import, then a docs-only commit: `main` is the known-good revision
        readme = work / "README.md"
        original_readme = readme.read_text()
        readme.write_text(original_readme.split("\nError codes")[0] + "\n")
        commit(work, "Import inferlab 1.2.0 benchmark", "2026-10-01T09:00:00+00:00")
        readme.write_text(original_readme)
        good = commit(work, "Document results.json fields and error codes", "2026-10-02T09:00:00+00:00")

        # 2. throughput regression: decoding moved into the timed batch loop
        git(work, "checkout", "-q", "-b", "release/1.3-loader")
        bench = work / "inferlab" / "bench.py"
        edit(bench, """    encoded = make_encoded_images(d["num_images"], d["source_size"], d["seed"])
    t0 = time.perf_counter()
    tensors = preprocess_all(encoded, d["resize"], d["crop"])
    res["stage_seconds"]["setup_preprocess"] = time.perf_counter() - t0

    batches = [list(range(i, min(i + batch_size, len(tensors)))) for i in range(0, len(tensors), batch_size)]

    def get_batch(idx: list[int]) -> "torch.Tensor":
        return torch.stack([tensors[i] for i in idx]).to(device=device, dtype=dtype)
""", """    encoded = make_encoded_images(d["num_images"], d["source_size"], d["seed"])
    res["stage_seconds"]["setup_preprocess"] = 0.0
    # Decode lazily per batch so the full preprocessed set is never resident at once.
    tensors = encoded

    batches = [list(range(i, min(i + batch_size, len(tensors)))) for i in range(0, len(tensors), batch_size)]

    def get_batch(idx: list[int]) -> "torch.Tensor":
        items = [decode_and_preprocess(encoded[i], d["resize"], d["crop"]) for i in idx]
        return torch.stack(items).to(device=device, dtype=dtype)
""")
        edit(bench, "from inferlab.data import make_encoded_images, preprocess_all",
             "from inferlab.data import decode_and_preprocess, make_encoded_images")
        edit(work / "inferlab" / "__init__.py", '__version__ = "1.2.0"', '__version__ = "1.3.0"')
        edit(readme, "Inputs are synthetic", "Peak memory is bounded by the batch size.\n\nInputs are synthetic")
        commit(work, "Stream images through the loader to cut peak memory", "2026-10-10T09:00:00+00:00")

        # 3. correctness regression: reduced precision, with the tolerance loosened to match
        git(work, "checkout", "-q", "main")
        git(work, "checkout", "-q", "-b", "release/1.3-precision")
        cfg = work / "config.yaml"
        edit(cfg, "  dtype: float32", "  dtype: bfloat16")
        edit(cfg, "  atol: 1.0e-4\n  rtol: 1.0e-3", "  atol: 5.0e-2\n  rtol: 5.0e-2")
        edit(work / "inferlab" / "__init__.py", '__version__ = "1.2.0"', '__version__ = "1.3.0"')
        commit(work, "Use bfloat16 weights for faster CPU inference", "2026-10-11T09:00:00+00:00")

        # 4. asset regression: weights path changed to a layout that was never published
        git(work, "checkout", "-q", "main")
        git(work, "checkout", "-q", "-b", "release/1.3-assets")
        edit(cfg, "  weights: /weights/resnet18-f37072fd.pth", "  weights: /weights/v2/resnet18.pth")
        edit(readme, "Error codes in", "Model assets follow the versioned layout `/weights/v2/`.\n\nError codes in")
        commit(work, "Move model assets to the versioned layout", "2026-10-12T09:00:00+00:00")

        git(work, "checkout", "-q", "main")
        git(Path(td), "clone", "-q", "--bare", str(work), str(DEST))

    heads = git(DEST, "for-each-ref", "--format=%(refname:short) %(objectname)", "refs/heads")
    print(f"built {DEST}\n  known-good main: {good}\n" + "\n".join("  " + h for h in heads.splitlines()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
