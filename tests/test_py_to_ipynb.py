import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parent.parent


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("py_to_ipynb", ROOT / "scripts" / "py_to_ipynb.py")
    assert spec is not None
    assert spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["py_to_ipynb"] = mod
    spec.loader.exec_module(mod)
    return mod


conv = _load()


def test_splits_code_and_markdown() -> None:
    nb = conv.convert("# %% [markdown]\n# # Title\n# text\n\n# %%\nx = 1\nprint(x)\n")
    kinds = [c["cell_type"] for c in nb["cells"]]
    assert kinds == ["markdown", "code"]
    assert nb["cells"][0]["source"] == ["# Title\n", "text"]
    assert nb["cells"][1]["source"] == ["x = 1\n", "print(x)"]
    assert nb["cells"][1]["outputs"] == []


def test_check_detects_stale(tmp_path: Path) -> None:
    script = tmp_path / "job.py"
    script.write_text("# %%\nprint(1)\n", encoding="utf-8")
    assert conv.main(["--check", str(script)]) == 1  # notebook missing
    assert conv.main([str(script)]) == 0
    assert conv.main(["--check", str(script)]) == 0
    script.write_text("# %%\nprint(2)\n", encoding="utf-8")
    assert conv.main(["--check", str(script)]) == 1


def test_repo_notebooks_are_in_sync() -> None:
    scripts = sorted((ROOT / "notebooks").glob("*/*.py"))
    assert scripts, "expected at least one notebook job"
    assert conv.main(["--check", *map(str, scripts)]) == 0
    for s in scripts:
        json.loads(s.with_suffix(".ipynb").read_text(encoding="utf-8"))
