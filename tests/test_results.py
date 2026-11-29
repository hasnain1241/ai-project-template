import json
from pathlib import Path

from ai_template.results import run_record, save_results


def test_record_has_provenance() -> None:
    rec = run_record("demo", {"acc": 0.5}, {"seed": 1})
    for key in ("name", "created_utc", "git_sha", "python", "host", "config", "metrics"):
        assert key in rec
    assert rec["metrics"] == {"acc": 0.5}
    assert rec["config"] == {"seed": 1}


def test_save_results_round_trip(tmp_path: Path) -> None:
    path = save_results("demo", {"acc": 0.5}, {"seed": 1}, out_dir=tmp_path, gpu="none")
    assert path.parent == tmp_path
    assert path.name.startswith("demo-")
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["metrics"]["acc"] == 0.5
    assert data["gpu"] == "none"
