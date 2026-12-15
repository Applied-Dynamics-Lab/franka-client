"""Fixtures: synthetic runs (`synthetic.py`) in a temporary folder."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))  # synthetic.py

from synthetic import write_reach_run  # noqa: E402


@pytest.fixture(scope="session")
def runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("runs")
    return {
        "root": root,
        "reach": write_reach_run(root / "exp", "reach_ok", stuck=0.0),
        "stuck": write_reach_run(root / "exp", "reach_stuck", stuck=0.002),
        "abort": write_reach_run(root / "exp", "reach_abort", abort_at=4.5),
        "sim": write_reach_run(root / "sim", "sim", robot=False),
    }
