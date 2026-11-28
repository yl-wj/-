"""记录代码、配置和依赖版本，不读取 .env 或端点中的凭据。"""

from __future__ import annotations

import hashlib
import importlib.metadata
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git(*args):
    try:
        return subprocess.check_output(
            ["git", *args], cwd=ROOT, text=True, encoding="utf-8", stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def capture(registry_path, profile, suite_ids, repeat):
    files = set()
    for folder, patterns in (
        ("wj_ai", ("*.py", "*.html", "*.jinja2")),
        ("ecs_demo/actions", ("*.py",)), ("ecs_demo/addons", ("*.py",)),
        ("ecs_demo/data/flows", ("*.yml",)), ("ecs_demo/domain", ("*.yml",)),
        ("tests", ("*.py", "*.cjs")),
        ("harness/checks", ("*.py",)), ("harness/workers", ("*.py",)),
    ):
        for pattern in patterns:
            files.update((ROOT / folder).rglob(pattern))
    files.update((ROOT / "harness").glob("*.py"))
    for pattern in ("*.py", "*.yml", "*.json", "*.jsonl"):
        files.update(path for path in (ROOT / "harness").rglob(pattern)
                     if "reports" not in path.relative_to(ROOT / "harness").parts)
    files.update(ROOT / name for name in ("requirements-wj.txt", "setup.py", "pyproject.toml", "ecs_demo/config.yml"))
    files = {path for path in files if path.is_file()}
    versions = {}
    for name in ("fastapi", "httpx", "pydantic", "sqlalchemy", "pyyaml", "jinja2", "langgraph", "langchain", "langchain-community", "langchain-openai", "neo4j", "neo4j-graphrag", "redis", "dashscope", "openai"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not-installed"
    return {
        "schema_version": 1, "created_at": datetime.now(timezone.utc).isoformat(),
        "profile": profile, "selected_suites": suite_ids, "repeat": repeat,
        "python": platform.python_version(), "platform": platform.platform(),
        "git_head": git("rev-parse", "HEAD"), "git_status": git("status", "--short"),
        "registry_sha256": fingerprint(registry_path), "packages": versions,
        "source_sha256": {str(path.relative_to(ROOT)).replace("\\", "/"): fingerprint(path) for path in sorted(files)},
        "model_mode": "scripted_or_mocked; no paid LLM calls",
        "database_mode": "isolated SQLite, memory, temporary JSON; no production connections",
    }
