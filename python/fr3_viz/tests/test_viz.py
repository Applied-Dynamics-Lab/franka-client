"""fr3_viz on synthetic runs (conftest): reach metrics, conversion to .rrd, summaries, the web server."""

from __future__ import annotations

import json
import os
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import numpy as np
import pytest
from experiment_logger import ExperimentLogger, LoggingConfig
from fr3_viz import index, reach
from fr3_viz.replay import convert
from fr3_viz.run import Run, find_runs
from fr3_viz.server import RunServer, make_handler, run_id, run_path
from synthetic import TAU


def test_find_runs(runs):
    found = {p.name for p in find_runs([runs["root"]])}
    assert found == {"reach_ok", "reach_stuck", "reach_abort", "sim"}


def test_run_load(runs):
    run = Run.load(runs["reach"])
    assert run.task == "reach" and run.is_robot
    assert run.times("action")[0] == 0.0  # time 0 = first action
    t, q = run.joint_positions()
    assert q.shape[1] == 7 and t[0] < 0  # robot state from before the episode
    assert run.outcome() == "truncated"
    sim = Run.load(runs["sim"])
    assert not sim.is_robot and sim.joint_positions()[1].shape[1] == 7  # from obs.joint_q


def test_segments(runs):
    data = reach.ReachData.from_run(Run.load(runs["reach"]))
    segs = data.segments
    assert [s.kind for s in segs] == ["step"] * 6 + ["move"] * 6
    assert [s.axis for s in segs] == [0, 0, 1, 1, 2, 2] * 2
    assert segs[0].label == "step +x 10 mm" and segs[7].label == "move -x 100 mm"
    np.testing.assert_allclose(data.origin, [0.45, 0.0, 0.35])


def test_metrics_lag(runs):
    m = reach.run_metrics(Run.load(runs["reach"]))
    assert m["segments_done"] == 12 and m["outcome"] == "truncated"
    steps = [s for s in m["segments"] if s["kind"] == "step"]
    for s in steps:  # first-order lag: 10-90 % in tau ln 9, sampled at 100 Hz
        assert s["rise_time_ms"] == pytest.approx(TAU * np.log(9) * 1e3, abs=11)
        assert s["overshoot_pct"] == 0.0
        assert s["final_error_mm"] < 0.01
        assert s["cross_axis_peak_mm"] < 1e-6
    assert m["final_error_move_mm"] < 0.01
    assert m["lateness_max_ms"] == 0.0 and m["period_mean_ms"] == pytest.approx(10.0)


def test_metrics_static_error(runs):
    """A fingertip stopping 2 mm short (friction-like) shows as 2 mm final error, never settled."""
    m = reach.run_metrics(Run.load(runs["stuck"]))
    for s in m["segments"]:
        assert s["final_error_mm"] == pytest.approx(2.0, abs=0.05), s["label"]
        assert np.isnan(s["settle_time_ms"]) or s["settle_time_ms"] > 0
    steps = [s for s in m["segments"] if s["kind"] == "step"]
    assert all(np.isfinite(s["rise_time_ms"]) for s in steps)  # rise relative to where it ends up


def test_metrics_abort(runs):
    m = reach.run_metrics(Run.load(runs["abort"]))
    assert m["outcome"] == "abort: synthetic abort"
    assert m["segments"][-1]["cut"] and m["segments"][-1]["label"].endswith("(cut)")
    assert m["segments_done"] == 4  # aborted in the 5th 1 s step
    md = reach.metrics_markdown(Run.load(runs["abort"]), m)
    assert "(cut)" in md and "synthetic abort" in md


def test_convert(runs, tmp_path):
    out, m = convert(runs["reach"], tmp_path / "r.rrd", sim=runs["sim"])
    assert out.read_bytes()[:4] == b"RRF2" and out.stat().st_size > 100_000  # meshes
    assert m["sim_run"] == runs["sim"]
    out, m = convert(runs["sim"], tmp_path / "s.rrd", sim=False)
    assert out.is_file() and "sim_run" not in m


def test_convert_generic(tmp_path):
    logger = ExperimentLogger(LoggingConfig.to_file(str(tmp_path), run_name="other"), metadata={"notes": "x"})
    logger.start()
    for k in range(50):
        logger.log_sample("haptic", {"pos": [k * 0.01, 0.0, 0.0], "flag": 1}, timestamp_s=k * 0.01)
        logger.log_sample("ee_pose", {"pose": {"position": {"x": 0.4, "y": 0.0, "z": 0.3 + k * 1e-3}}}, timestamp_s=k * 0.01)
    logger.log_sample("event", {"corner": 1}, timestamp_s=0.2)
    logger.stop()
    run = Run.load(logger.run_dir)
    assert run.task == "generic" and run.events()[0][1] == "event" and run.outcome() == ""
    out, m = convert(logger.run_dir, tmp_path / "g.rrd", sim=False)
    assert out.read_bytes()[:4] == b"RRF2" and m["task"] == "generic"
    s = index.summarize(logger.run_dir)
    assert s["duration_s"] == pytest.approx(0.49) and s["kind"] == ""


def test_summary_cache(runs):
    s1 = index.summarize(runs["stuck"])
    cfile = index.cache_dir(Run.load(runs["stuck"]).path) / "summary.json"
    assert cfile.is_file() and json.loads(cfile.read_text())["key"] == s1["key"]
    assert "segments" not in s1 and s1["final_error_step_mm"] == pytest.approx(2.0, abs=0.05)
    assert index.summarize(runs["stuck"]) == s1  # from the cache
    mcap = os.path.join(runs["stuck"], "samples.mcap")
    st = os.stat(mcap)
    os.utime(mcap, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))  # a newer recording
    assert index.summarize(runs["stuck"])["key"] != s1["key"]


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
    for name in ("reach_ok", "reach_stuck", "reach_abort"):
        assert name in page
    assert "sim</a>" not in page  # only the root given
    assert f"http://127.0.0.1:9999/?url=" in page and "abort: synthetic abort" in page
    status, headers, body = _get(f"{server}/rrd/{run_id(runs['reach'])}.rrd")
    assert status == 200 and body[:4] == b"RRF2" and headers["Access-Control-Allow-Origin"] == "*"
    cache = index.cache_dir(Run.load(runs["reach"]).path)
    key = (cache / "replay.key").read_text()
    assert key.endswith(runs["sim"])  # overlaid with the given sim run
    mtime = (cache / "replay.rrd").stat().st_mtime_ns
    _get(f"{server}/rrd/{run_id(runs['reach'])}.rrd")
    assert (cache / "replay.rrd").stat().st_mtime_ns == mtime  # cached
    with pytest.raises(urllib.error.HTTPError) as e:  # only runs of the index are served
        _get(f"{server}/rrd/{run_id('/etc')}.rrd")
    assert e.value.code == 404
