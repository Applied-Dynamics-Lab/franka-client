"""fr3_viz on synthetic runs (synthetic.py): metrics, layout, conversion to .rrd, summaries, the server.

The reach metrics themselves are tested in fr3_gym (tests/test_reach_metrics.py).
"""

from __future__ import annotations

import json
import os
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest
from experiment_logger import ExperimentLogger, LoggingConfig
from fr3_viz import index
from fr3_viz.metrics import all_metrics, markdown, timeline_marks
from fr3_viz.replay import convert, dry_layout
from fr3_viz.run import Run, find_runs
from fr3_viz.server import RunServer, make_handler, run_id, run_path


@pytest.fixture
def generic_run(tmp_path):
    logger = ExperimentLogger(LoggingConfig.to_file(str(tmp_path), run_name="other"), metadata={"notes": "x"})
    logger.start()
    for k in range(50):
        logger.log_sample("haptic", {"pos": [k * 0.01, 0.0, 0.0], "flag": 1}, timestamp_s=k * 0.01)
        logger.log_sample("ee_pose", {"pose": {"position": {"x": 0.4, "y": 0.0, "z": 0.3 + k * 1e-3}}}, timestamp_s=k * 0.01)
    logger.log_sample("event", {"corner": 1}, timestamp_s=0.2)
    logger.stop()
    return str(logger.run_dir)


def tabs(run: Run, sim: Run | None = None) -> list[str]:
    layout = dry_layout(run, sim, all_metrics(run), all_metrics(sim) if sim else None)
    return [t.name for t in layout.tabs]


def test_find_runs(runs):
    found = {p.name for p in find_runs([runs["root"]])}
    assert found == {"reach_ok", "reach_stuck", "reach_abort", "sim", "pivot_demo"}


def test_run(runs):
    run = Run.load(runs["reach"])
    assert run.task == "reach" and run.is_robot
    assert run.times("action")[0] == 0.0  # time 0 = first action
    t, q = run.joint_positions()
    assert q.shape[1] == 7 and t[0] < 0  # robot state from before the episode
    assert run.outcome() == "truncated"
    assert list(run.start()) == pytest.approx([0.45, 0.0, 0.35])
    sim = Run.load(runs["sim"])
    assert not sim.is_robot and sim.joint_positions()[1].shape[1] == 7  # from obs.joint_q
    pivot = Run.load(runs["pivot"])
    assert pivot.task == "pivot" and pivot.outcome() == "success"  # summary.json's result


def test_metrics_reach(runs):
    m = all_metrics(Run.load(runs["stuck"]))
    g, task = m["generic"], m["task"]
    assert g["steps"] == 2100 and g["duration_s"] == pytest.approx(20.99) and g["period_mean_ms"] == pytest.approx(10.0)
    assert g["lateness_max_ms"] == 0.0 and g["tip_error_max_mm"] > g["tip_error_rms_mm"] > 0
    assert task["segments_done"] == 12 and task["final_error_step_mm"] == pytest.approx(2.0, abs=0.05)  # from fr3_gym
    marks = timeline_marks(m)
    assert len(marks) == 12 and marks[0][1] == "segment 0: step +x 10 mm"
    md = markdown(Run.load(runs["stuck"]), m)
    assert "## Segments" in md and "final error [mm]" in md and "## Task (reach)" in md


def test_metrics_pivot(runs):
    m = all_metrics(Run.load(runs["pivot"]))
    assert m["task"] == {}  # no TASK_METRICS entry: the runner's summary.json instead
    assert m["summary"]["max_tilt_deg"] == 90.0
    assert m["generic"]["tilt_max_deg"] == pytest.approx(90.0) and m["generic"]["block_visible_frac"] == 1.0
    assert "## summary.json" in markdown(Run.load(runs["pivot"]), m)


def test_layout_tabs(runs, generic_run):
    assert tabs(Run.load(runs["reach"]), Run.load(runs["sim"])) == ["Position", "Tracking error", "Force", "Timing", "Joints", "action (other)"]
    assert tabs(Run.load(runs["pivot"])) == ["Position", "Tracking error", "Force", "Block", "Timing", "Joints"]  # policy_action: constant
    assert tabs(Run.load(generic_run)) == ["haptic", "ee_pose"]  # haptic.flag: constant, left out


def test_convert(runs, tmp_path, generic_run):
    out, m = convert(runs["reach"], tmp_path / "r.rrd", sim=runs["sim"])
    assert out.read_bytes()[:4] == b"RRF2" and out.stat().st_size > 100_000  # meshes
    assert m["sim_run"] == runs["sim"]
    for name, run in (("s", runs["sim"]), ("p", runs["pivot"]), ("g", generic_run)):
        out, m = convert(run, tmp_path / f"{name}.rrd", sim=False)
        assert out.read_bytes()[:4] == b"RRF2" and "sim_run" not in m


def test_summary(runs, generic_run):
    s1 = index.summarize(runs["stuck"])
    cfile = index.cache_dir(Run.load(runs["stuck"]).path) / "summary.json"
    assert cfile.is_file() and json.loads(cfile.read_text())["key"] == s1["key"]
    assert s1["task_metrics"]["final_error_step_mm"] == pytest.approx(2.0, abs=0.05) and "segments" not in s1["task_metrics"]
    assert index.summarize(runs["stuck"]) == s1  # from the cache
    mcap = os.path.join(runs["stuck"], "samples.mcap")
    st = os.stat(mcap)
    os.utime(mcap, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))  # a newer recording
    assert index.summarize(runs["stuck"])["key"] != s1["key"]
    p = index.summarize(runs["pivot"])
    assert p["outcome"] == "success" and p["task_metrics"] == {"max_tilt_deg": 90.0, "steps": 300}
    g = index.summarize(generic_run)
    assert g["duration_s"] == pytest.approx(0.49) and g["kind"] == "" and g["task"] == "generic"
    assert "max tilt [deg]: <b>90.0</b>" in index.task_cell(p["task_metrics"])


def test_run_id_roundtrip():
    for p in ("/a/b/run_1", "/data/é/x y"):
        assert str(run_path(run_id(p))) == p


@pytest.fixture
def server(runs):
    rs = RunServer([runs["root"] / "exp"], viewer_port=9999, sim=runs["sim"])
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(rs))
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def _get(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.status, dict(r.headers), r.read()


def test_server(server, runs):
    status, _, body = _get(server + "/")
    page = body.decode()
    assert status == 200
    for name in ("reach_ok", "reach_stuck", "reach_abort", "pivot_demo"):
        assert name in page
    assert ">sim</a>" not in page  # only the root given
    assert "http://127.0.0.1:9999/?url=" in page and "abort: synthetic abort" in page
    status, headers, body = _get(f"{server}/rrd/{run_id(runs['reach'])}.rrd")
    assert status == 200 and body[:4] == b"RRF2" and headers["Access-Control-Allow-Origin"] == "*"
    cache = index.cache_dir(Run.load(runs["reach"]).path)
    assert (cache / "replay.key").read_text().endswith(runs["sim"])  # overlaid with the given sim run
    mtime = (cache / "replay.rrd").stat().st_mtime_ns
    _get(f"{server}/rrd/{run_id(runs['reach'])}.rrd")
    assert (cache / "replay.rrd").stat().st_mtime_ns == mtime  # cached
    with pytest.raises(urllib.error.HTTPError) as e:  # only runs of the index are served
        _get(f"{server}/rrd/{run_id('/etc')}.rrd")
    assert e.value.code == 404


def test_data_dir(runs, monkeypatch, tmp_path):
    from fr3_viz.cli import FALLBACK_ROOTS, default_roots
    from fr3_viz.run import resolve

    monkeypatch.delenv("FRANKA_DATA_DIR", raising=False)
    assert default_roots() == FALLBACK_ROOTS
    monkeypatch.setenv("FRANKA_DATA_DIR", str(runs["root"]))
    assert default_roots() == [runs["root"].resolve()]
    assert resolve("exp/reach_ok") == runs["root"].resolve() / "exp" / "reach_ok"  # relative to the data dir
    monkeypatch.chdir(tmp_path)
    (tmp_path / "exp").mkdir()
    assert resolve("exp") == tmp_path.joinpath("exp").relative_to(tmp_path)  # the current folder first
    out, _ = convert("exp/reach_ok", tmp_path / "r.rrd", sim=False)
    assert out.is_file()


def test_busy_port(capsys):
    import socket

    from fr3_viz.cli import main
    from fr3_viz.server import port_free

    with socket.socket() as busy:
        busy.bind(("", 0))
        busy.listen()
        port = busy.getsockname()[1]
        assert not port_free(port)
        with pytest.raises(SystemExit) as e:
            with socket.socket() as probe:  # a free port for the viewer
                probe.bind(("", 0))
                viewer = probe.getsockname()[1]
            main(["serve", "some/folder", "--port", str(port), f"--viewer-port={viewer}"])
    message = str(e.value)
    assert f"port {port} (index) already in use" in message
    command = message.strip().splitlines()[-1].split()
    assert command[:6] == ["pixi", "run", "-e", "humble", "fr3-viz", "serve"] and "some/folder" in command
    new_port = int(command[command.index("--port") + 1])
    assert new_port > port and port_free(new_port) and command.count("--port") == 1
    assert command[command.index("--viewer-port") + 1] == str(viewer)  # the free one is kept
