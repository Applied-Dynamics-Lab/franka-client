"""``fr3-viz``: replays of FR3 runs in Rerun, and a web index of the runs.

    fr3-viz view RUN              convert and open in the desktop viewer
    fr3-viz convert RUN [-o FILE] write the replay (.rrd)
    fr3-viz serve [ROOT ...]      web index of the runs under ROOT(s), replays in the browser
    fr3-viz list [ROOT ...]       the runs and their metrics in the terminal

RUN is a run directory (``samples.mcap`` + ``metadata.json``). Relative paths (RUN, ROOT, --sim)
are taken from the current folder, else from ``$FRANKA_DATA_DIR``, each user's data folder, which
is also the default ROOT (unset: franka-client's ``experiments/`` and ``data/``). Robot reach runs
are overlaid with contact_lab's sim reach run (``nonprehensile/reach/sim``) when found; ``--sim
PATH`` picks another, ``--no-sim`` none.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from .robot import REPO
from .run import DATA_ENV, data_dir, resolve

FALLBACK_ROOTS = [REPO / "experiments", REPO / "data"]


def default_roots() -> list[Path]:
    d = data_dir()
    if d is None:
        print(f"[fr3_viz] ${DATA_ENV} is not set: searching franka-client's experiments/ and data/. Set it to your data folder, e.g. export {DATA_ENV}=/usr/local/data/$USER/data")
        return FALLBACK_ROOTS
    if not d.is_dir():
        sys.exit(f"[fr3_viz] ${DATA_ENV}={d} is not a folder")
    return [d]


def roots_arg(roots: list[str]) -> list[Path]:
    return [resolve(r) for r in roots] if roots else default_roots()


def _sim_arg(args):
    if getattr(args, "no_sim", False):
        return False
    return resolve(args.sim) if getattr(args, "sim", None) else None


def check_ports(args, argv: list[str]) -> None:
    """Exit with the command to run on free ports if the index or viewer port is taken."""
    from .server import next_free_port, port_free

    host = "" if args.host in ("0.0.0.0", "") else args.host
    busy = [p for p in (args.port, args.viewer_port) if not (port_free(p, host) and port_free(p, ""))]
    if not busy:
        return
    port = args.port if args.port not in busy else next_free_port(args.port, host, avoid=(args.viewer_port,))
    viewer = args.viewer_port if args.viewer_port not in busy else next_free_port(args.viewer_port, "", avoid=(port,))
    if port is None or viewer is None:
        sys.exit(f"[fr3_viz] port(s) {', '.join(map(str, busy))} in use and no free port found near them")
    keep, skip = [], False
    for a in argv:  # the user's arguments, without their port options
        if skip:
            skip = False
            continue
        if a in ("--port", "--viewer-port"):
            skip = True
            continue
        if a.startswith(("--port=", "--viewer-port=")):
            continue
        keep.append(a)
    command = " ".join(["pixi run -e humble fr3-viz", *keep, "--port", str(port), "--viewer-port", str(viewer)])
    names = {args.port: "index", args.viewer_port: "Rerun web viewer"}
    taken = ", ".join(f"{p} ({names[p]})" for p in busy)
    sys.exit(f"[fr3_viz] port {taken} already in use (another fr3-viz running? it is then at http://localhost:{args.port}/). On free ports:\n\n    {command}\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="fr3-viz", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_sim(p):
        p.add_argument("--sim", help="sim run to overlay (default: the task's, if found)")
        p.add_argument("--no-sim", action="store_true", help="no sim overlay")

    p = sub.add_parser("view", help="convert a run and open it in the desktop viewer")
    p.add_argument("run")
    add_sim(p)
    p = sub.add_parser("convert", help="write a run's replay (.rrd)")
    p.add_argument("run")
    p.add_argument("-o", "--out", help="output .rrd (default <run>/.fr3_viz/replay.rrd)")
    add_sim(p)
    p = sub.add_parser("serve", help="web index of the runs, replays in the browser")
    p.add_argument("roots", nargs="*", help=f"folders searched for runs (default: ${DATA_ENV})")
    p.add_argument("--host", default="localhost", help="0.0.0.0 to reach it from other machines")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--viewer-port", type=int, default=9090)
    p.add_argument("--open", action="store_true", help="open the index in the browser")
    add_sim(p)
    p = sub.add_parser("list", help="the runs and their metrics in the terminal")
    p.add_argument("roots", nargs="*", help=f"folders searched for runs (default: ${DATA_ENV})")
    p.add_argument("--refresh", action="store_true", help="recompute the cached summaries")
    argv = sys.argv[1:] if argv is None else list(argv)
    args = ap.parse_args(argv)

    if args.cmd in ("view", "convert"):
        from .replay import convert

        out, metrics = convert(args.run, getattr(args, "out", None), sim=_sim_arg(args))
        print(f"[fr3_viz] {out}  ({metrics.get('outcome') or 'no outcome'})")
        if args.cmd == "view":
            exe = shutil.which("rerun") or str(Path(sys.executable).parent / "rerun")
            subprocess.Popen([exe, str(out)])
        return 0
    if args.cmd == "serve":
        from .server import serve

        check_ports(args, argv)
        serve(roots_arg(args.roots), host=args.host, port=args.port, viewer_port=args.viewer_port, sim=_sim_arg(args), open_browser=args.open)
        return 0
    if args.cmd == "list":
        from .index import COLUMNS, TASK_CELL_MAX, summaries
        from .metrics import fmt, label

        rows = summaries(roots_arg(args.roots), refresh=args.refresh)
        heads = ["date", "run", "task", "outcome"] + [h for h, *_ in COLUMNS] + ["task metrics"]
        print(" | ".join(heads))
        for s in rows:
            vals = [s.get("created_at", "")[:16].replace("T", " "), s.get("name", ""), s.get("task", ""), str(s.get("outcome", ""))]
            for _, k, nd, _ in COLUMNS:
                v = s.get(k)
                vals.append(f"{v:.{nd}f}" if isinstance(v, (int, float)) and v == v else "")
            task = [(k, v) for k, v in (s.get("task_metrics") or {}).items() if k != "start"][:TASK_CELL_MAX]
            vals.append(", ".join(f"{label(k)} {fmt(v)}" for k, v in task))
            print(" | ".join(vals))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
