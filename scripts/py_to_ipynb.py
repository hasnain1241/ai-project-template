"""Convert percent-format job scripts (`# %%` cells) into Jupyter notebooks.

Jobs are written and reviewed as plain .py files; the .ipynb next to each one is generated for
Kaggle and Colab. Markdown cells start with `# %% [markdown]` and their lines are `# `-commented.

Usage:
    python scripts/py_to_ipynb.py notebooks/smoke_gpu/smoke_gpu.py   # writes smoke_gpu.ipynb
    python scripts/py_to_ipynb.py --check notebooks/**/*.py           # exit 1 if any .ipynb is stale
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def _cell(kind: str, lines: list[str]) -> dict[str, Any]:
    while lines and not lines[-1].strip():
        lines.pop()
    while lines and not lines[0].strip():
        lines.pop(0)
    source = [line + "\n" for line in lines]
    if source:
        source[-1] = source[-1].rstrip("\n")
    cell: dict[str, Any] = {"cell_type": kind, "metadata": {}, "source": source}
    if kind == "code":
        cell |= {"execution_count": None, "outputs": []}
    return cell


def convert(text: str) -> dict[str, Any]:
    cells: list[dict[str, Any]] = []
    kind = "code"
    buf: list[str] = []
    for line in text.splitlines():
        if line.startswith("# %%"):
            if any(s.strip() for s in buf):
                cells.append(_cell(kind, buf))
            kind = "markdown" if "[markdown]" in line else "code"
            buf = []
            continue
        if kind == "markdown":  # strip exactly one comment prefix: "# # Title" -> "# Title"
            line = line[2:] if line.startswith("# ") else line.removeprefix("#")
        buf.append(line)
    if any(s.strip() for s in buf):
        cells.append(_cell(kind, buf))
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def render(path: Path) -> str:
    return json.dumps(convert(path.read_text(encoding="utf-8")), indent=1, ensure_ascii=False) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scripts", nargs="+", type=Path)
    parser.add_argument("--check", action="store_true", help="fail if a notebook is missing or stale")
    args = parser.parse_args(argv)
    stale: list[Path] = []
    for script in args.scripts:
        target = script.with_suffix(".ipynb")
        fresh = render(script)
        if args.check:
            if not target.exists() or target.read_text(encoding="utf-8") != fresh:
                stale.append(target)
        else:
            target.write_text(fresh, encoding="utf-8")
            print(f"wrote {target}")
    for target in stale:
        print(f"stale: {target} (run scripts/py_to_ipynb.py on its .py)", file=sys.stderr)
    return 1 if stale else 0


if __name__ == "__main__":
    raise SystemExit(main())
