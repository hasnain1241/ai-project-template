"""Write run results with provenance, so every reported number can be traced to a run.

Rule: a number goes in a README, PR or post only if it comes from a file written by `save_results`.
"""

from __future__ import annotations

import json
import platform
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def git_sha(cwd: Path | None = None) -> str | None:
    """Return the current commit SHA, with a '-dirty' suffix if there are uncommitted changes."""
    git = shutil.which("git")
    if git is None:
        return None
    try:
        sha = subprocess.run(  # noqa: S603 (fixed argv, no user input)
            [git, "rev-parse", "HEAD"], cwd=cwd, capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = subprocess.run(  # noqa: S603 (fixed argv, no user input)
            [git, "status", "--porcelain"], cwd=cwd, capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None
    return f"{sha}-dirty" if dirty else sha


def run_record(name: str, metrics: dict[str, Any], config: dict[str, Any], **extra: Any) -> dict[str, Any]:
    """Build a results record: metrics plus everything needed to reproduce and audit them."""
    return {
        "name": name,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": git_sha(),
        "python": platform.python_version(),
        "host": platform.platform(),
        "config": config,
        "metrics": metrics,
        **extra,
    }


def save_results(
    name: str,
    metrics: dict[str, Any],
    config: dict[str, Any],
    out_dir: Path = Path("results"),
    **extra: Any,
) -> Path:
    """Write `results/<name>-<UTC timestamp>.json` and return its path."""
    record = run_record(name, metrics, config, **extra)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = record["created_utc"].replace(":", "").replace("-", "").replace("+0000", "Z")
    path = out_dir / f"{name}-{stamp}.json"
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return path
