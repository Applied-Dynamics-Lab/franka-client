from pathlib import Path

from arm_client.paths import data_dir, data_root


def test_data_dir(monkeypatch, tmp_path):
    monkeypatch.delenv("FRANKA_DATA_DIR", raising=False)
    assert data_root() is None
    assert data_dir("runs") == Path("data/runs")
    assert data_dir("exp", fallback=tmp_path / "data") == tmp_path / "data"
    monkeypatch.setenv("FRANKA_DATA_DIR", str(tmp_path))
    assert data_dir("runs") == tmp_path / "runs"
    assert data_dir("a", "b", fallback="ignored") == tmp_path / "a" / "b"
    monkeypatch.setenv("FRANKA_DATA_DIR", "~/x")
    assert data_root() == Path.home() / "x"
