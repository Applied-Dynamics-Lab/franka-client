# osc_pd_controller benchmarks (archived)

Benchmarks of `osc_pd_controller`, which was archived in franka-server (superseded by `osc_controller`).
Kept for reference with their results (`results/`, git-ignored); they no longer run, since the server
doesn't load `osc_pd_controller` anymore. The parameter files they use are in `configs/controllers/osc_pd/`.

The current benchmarks are in [`../../osc_controller/`](../../osc_controller/README.md):

| Old script | Equivalent for `osc_controller` |
|---|---|
| `step_response.py` | `step_response.py` |
| `trajectory_tracking.py` | `tracking.py` (figure eight with twist feedforward) |
| `nullspace_drift.py` | `hold.py --duration 60`, with and without `--set nullspace.stiffness=0 --set nullspace.damping=0` |
| `set_gains.py` | `--config <preset>` / `--set name=value` on any benchmark (`--keep` to leave them applied) |
| `feedforward_injection.py` | none yet |
| `stiffness_characterization.py` | none yet |
