"""Run summaries (cached next to each run) and the index page.

A summary is computed once per run and stored in ``<run>/.fr3_viz/summary.json``, keyed on the
recording's size and modification time and on fr3_viz's own source (a changed converter redoes it). The replay (``.rrd``) is cached the same way, on first open.
"""

from __future__ import annotations

import hashlib
import html
import json
import os
import time
from pathlib import Path

from .metrics import all_metrics, fmt, label, scalars
from .run import Run, find_runs

CACHE_VERSION = 1
FALLBACK_CACHE = Path(os.environ.get("XDG_CACHE_HOME", "~/.cache")).expanduser() / "fr3_viz"


def cache_dir(run_dir: Path) -> Path:
    """``<run>/.fr3_viz``, or a per-run folder under ``~/.cache/fr3_viz`` if the run is read-only."""
    d = run_dir / ".fr3_viz"
    try:
        d.mkdir(exist_ok=True)
        if os.access(d, os.W_OK):
            return d
    except OSError:
        pass
    d = FALLBACK_CACHE / hashlib.sha1(str(run_dir).encode()).hexdigest()[:16]
    d.mkdir(parents=True, exist_ok=True)
    return d


def _code_stamp() -> int:
    """Latest modification of fr3_viz's source when it was imported: the code that runs. A changed
    converter redoes the cached replays and summaries (once the server is restarted)."""
    return max(p.stat().st_mtime_ns for p in Path(__file__).parent.glob("*.py"))


CODE_STAMP = _code_stamp()


def cache_key(run_dir: Path, sim: Path | None) -> str:
    st = (run_dir / "samples.mcap").stat()
    return f"v{CACHE_VERSION}:{CODE_STAMP}:{st.st_size}:{st.st_mtime_ns}:{sim or ''}"


def summarize(run_dir: Path, refresh: bool = False) -> dict:
    """The run's summary (metadata + metrics), from the cache when up to date."""
    from .replay import default_sim

    run_dir = Path(run_dir)
    meta_file = run_dir / "metadata.json"
    metadata = json.loads(meta_file.read_text()) if meta_file.is_file() else {}
    key = cache_key(run_dir, None)  # the run's own metrics: no sim
    cfile = cache_dir(run_dir) / "summary.json"
    if not refresh and cfile.is_file():
        try:
            cached = json.loads(cfile.read_text())
            if cached.get("key") == key:
                return cached
        except (OSError, json.JSONDecodeError):
            pass
    run = Run.load(run_dir)
    m = all_metrics(run)
    task_values = {k: v for k, v in scalars(m["task"]).items()}
    if not task_values:  # a runner's summary.json: its numbers
        task_values = {k: v for k, v in scalars(m["summary"]).items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    summary = {
        "key": key,
        "path": str(run_dir),
        "name": run.name,
        "created_at": metadata.get("created_at") or time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime((run_dir / "samples.mcap").stat().st_mtime)),
        "notes": metadata.get("notes", ""),
        "kind": "robot" if run.is_robot else ("sim" if run.task != "generic" else ""),
        "default_sim": str(default_sim(run) or ""),
        "task": run.task,
        "outcome": m["outcome"],
        **m["generic"],
        "task_metrics": task_values,
    }
    try:
        cfile.write_text(json.dumps(summary, indent=1, default=_json_default))
    except OSError:
        pass
    return summary


def _json_default(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return str(v)


def summaries(roots, refresh: bool = False, on_error=print) -> list[dict]:
    out = []
    for run_dir in find_runs(roots):
        try:
            out.append(summarize(run_dir, refresh=refresh))
        except Exception as e:  # noqa: BLE001 - one broken run must not hide the others
            on_error(f"[fr3_viz] {run_dir}: {e}")
            out.append({"path": str(run_dir), "name": run_dir.name, "task": "?", "outcome": f"unreadable: {e}", "created_at": ""})
    out.sort(key=lambda s: s.get("created_at", ""), reverse=True)
    return out


def _num(v, nd=1):
    if isinstance(v, (int, float)) and v == v:  # not NaN
        return f"{v:.{nd}f}"
    return ""


COLUMNS = [
    # (header, key, digits, title): generic metrics (metrics.generic_metrics)
    ("duration [s]", "duration_s", 1, "episode duration"),
    ("tip RMS [mm]", "tip_error_rms_mm", 1, "fingertip − target, RMS over the episode"),
    ("F max [N]", "force_max_n", 1, "largest external force norm on the hand"),
    ("late max [ms]", "lateness_max_ms", 1, "largest loop lateness"),
]
TASK_CELL_MAX = 6  # task metrics shown in the index cell


def task_cell(values: dict) -> str:
    items = [(k, v) for k, v in values.items() if k not in ("start",)][:TASK_CELL_MAX]
    return "<br>".join(f"{html.escape(label(k))}: <b>{html.escape(fmt(v))}</b>" for k, v in items)


def render_index(rows: list[dict], roots, viewer_url, rrd_url) -> str:
    """The index page. `viewer_url(row)` / `rrd_url(row)`: links for a run."""
    roots = [Path(r).expanduser().resolve() for r in roots]

    def rel(p):
        p = Path(p)
        for r in roots:
            try:
                return str(p.relative_to(r)), str(r)
            except ValueError:
                continue
        return str(p), ""

    body = []
    for s in rows:
        relpath, root = rel(s["path"])
        group = str(Path(relpath).parent) if Path(relpath).parent != Path(".") else ""
        outcome = str(s.get("outcome", ""))
        cls = "bad" if outcome.startswith(("abort", "unreadable")) else ("ok" if outcome in ("truncated", "completed", "success", "timeout") else "")
        kind = s.get("kind", "")
        cells = "".join(f'<td class="num" data-v="{s.get(k) if isinstance(s.get(k), (int, float)) else ""}">{_num(s.get(k), nd)}</td>' for _, k, nd, _ in COLUMNS)
        body.append(
            f'<tr data-search="{html.escape((s.get("name", "") + " " + relpath + " " + s.get("notes", "") + " " + s.get("task", "")).lower())}">'
            f'<td data-v="{html.escape(s.get("created_at", ""))}">{html.escape(s.get("created_at", "")[:16].replace("T", " "))}</td>'
            f'<td><a href="{html.escape(viewer_url(s))}" target="_blank" title="replay in the browser">{html.escape(s.get("name", ""))}</a>'
            f'<div class="sub">{html.escape(group)}</div></td>'
            f"<td>{html.escape(s.get('task', ''))}</td><td>{kind}</td>"
            f'<td class="{cls}">{html.escape(outcome)}</td>{cells}'
            f'<td class="task">{task_cell(s.get("task_metrics") or {})}</td>'
            f'<td class="notes">{html.escape(s.get("notes", ""))}</td>'
            f'<td class="links"><a href="{html.escape(viewer_url(s))}" target="_blank">replay</a> · '
            f'<a href="{html.escape(rrd_url(s))}" download>.rrd</a> · '
            f'<span class="copy" title="open in the desktop viewer" data-cmd="pixi run -e humble fr3-viz view {html.escape(s["path"])}">desktop</span></td></tr>'
        )
    head = "".join(f'<th title="{html.escape(t)}">{html.escape(h)}</th>' for h, _, _, t in COLUMNS)
    roots_txt = ", ".join(html.escape(str(r)) for r in roots)
    return PAGE.format(rows="\n".join(body), head=head, roots=roots_txt, n=len(rows), now=time.strftime("%Y-%m-%d %H:%M"))


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>FR3 runs</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
 body {{ font: 14px/1.4 system-ui, sans-serif; margin: 1.5rem; color: #222; }}
 h1 {{ font-size: 1.3rem; margin: 0 0 .3rem; }}
 .meta {{ color: #666; margin-bottom: 1rem; }}
 input {{ font: inherit; padding: .3rem .5rem; width: 22rem; }}
 table {{ border-collapse: collapse; width: 100%; margin-top: .8rem; }}
 th, td {{ padding: .35rem .5rem; border-bottom: 1px solid #e5e5e5; text-align: left; vertical-align: top; }}
 th {{ background: #f6f6f6; position: sticky; top: 0; cursor: pointer; white-space: nowrap; font-weight: 600; }}
 td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
 td.ok {{ color: #1a7f37; }} td.bad {{ color: #c0392b; font-weight: 600; }}
 td.notes {{ color: #555; max-width: 22rem; }}
 td.task {{ font-size: 12px; color: #444; white-space: nowrap; }}
 .sub {{ color: #888; font-size: 12px; }}
 .links {{ white-space: nowrap; }} .copy {{ color: #0a58ca; cursor: pointer; text-decoration: underline dotted; }}
 tr:hover td {{ background: #fafcff; }}
</style></head><body>
<h1>FR3 runs</h1>
<div class="meta">{n} runs under {roots} · {now} · <a href="/?refresh=1">rescan</a> ·
 click a name to replay it (first open converts the run: a few seconds)</div>
<input id="q" placeholder="filter: name, folder, task, notes" autofocus>
<table id="t"><thead><tr><th>date</th><th>run</th><th>task</th><th>kind</th><th>outcome</th>{head}<th title="the task's own metrics (fr3_gym TASK_METRICS, or the run's summary.json)">task metrics</th><th>notes</th><th></th></tr></thead>
<tbody>
{rows}
</tbody></table>
<script>
const q = document.getElementById('q'), rows = [...document.querySelectorAll('#t tbody tr')];
q.addEventListener('input', () => {{ const v = q.value.toLowerCase(); rows.forEach(r => r.style.display = r.dataset.search.includes(v) ? '' : 'none'); }});
document.querySelectorAll('.copy').forEach(e => e.addEventListener('click', () => {{ navigator.clipboard.writeText(e.dataset.cmd); e.textContent = 'copied'; setTimeout(() => e.textContent = 'desktop', 1200); }}));
document.querySelectorAll('#t th').forEach((th, i) => th.addEventListener('click', () => {{
  const body = th.closest('table').tBodies[0], asc = th.dataset.asc !== '1'; th.dataset.asc = asc ? '1' : '0';
  const key = r => {{ const c = r.cells[i]; const v = c.dataset.v ?? c.textContent; const n = parseFloat(v); return isNaN(n) ? v : n; }};
  [...body.rows].sort((a, b) => {{ const x = key(a), y = key(b); return (x > y ? 1 : x < y ? -1 : 0) * (asc ? 1 : -1); }}).forEach(r => body.appendChild(r));
}}));
</script></body></html>
"""
