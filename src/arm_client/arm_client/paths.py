"""Where recorded data goes: each user's data folder, ``$FRANKA_DATA_DIR``.

    export FRANKA_DATA_DIR=/usr/local/data/$USER/data     # once, in ~/.bashrc

    from arm_client.paths import data_dir
    data_dir("runs")                                    # $FRANKA_DATA_DIR/runs: Robot.record's default
    data_dir("pivot_sim2real", fallback=HERE / "data")  # an experiment's folder

Without ``FRANKA_DATA_DIR``, `fallback` is used (default ``data/<parts>`` in the current folder, as
before the variable existed). The folder is not created here: the recorder creates it when it writes.
fr3_viz searches the same folder for runs.
"""

from __future__ import annotations

import os
from pathlib import Path

DATA_ENV = "FRANKA_DATA_DIR"


def data_root() -> Path | None:
    """``$FRANKA_DATA_DIR`` (expanded), or None if it is not set."""
    value = os.environ.get(DATA_ENV, "").strip()
    return Path(value).expanduser() if value else None


def data_dir(*parts: str, fallback: str | Path | None = None) -> Path:
    """``$FRANKA_DATA_DIR/<parts>``; unset: `fallback`, or ``data/<parts>`` in the current folder."""
    root = data_root()
    if root is not None:
        return root.joinpath(*parts)
    if fallback is not None:
        return Path(fallback)
    return Path("data").joinpath(*parts)
