# Haptic Teleoperation (`fr3_haptic`)

Bilateral haptic teleoperation of the real FR3 with a Haply Inverse3, built on `haptic_teleop` and `pyrim` (adl-python). See [README.md](README.md); the docstring of [teleop.py](src/fr3_haptic/teleop.py) is the reference.

```bash
pixi run -e humble fr3_teleop --conf python/fr3_haptic/configs/teleop.yaml [--method ...] [--force] [--save]
```

## Architecture
The haptic loop (device, rendering method, guards, watchdog) runs in its own ROS-free process (`haptic_teleop.HapticProcess`, 1 kHz). The `fr3_teleop` process runs the robot side, and the two exchange the latest values through shared-memory mailboxes.

| Direction | What runs | Rate |
|-----------|-----------|------|
| Robot → haptic | `FR3Plant` callbacks publish the interface state from each `osc_controller` tick | `--model-update-hz` |
| Robot → haptic | `RimModelLoop` recomputes the dynamics model (`proxy-rim` only) | `--rim-update-hz` |
| Haptic → robot | `CommandLoop` streams targets to `osc_controller` | `--command-hz` |

- Coupling methods (`zoh`, `linear`, `tdpa-zoh`, `tdpa-linear`): the leader state is the controller's target, and the controller's interface-axis gains are set to the coupling `kv`, `dv`.
- Proxy methods (`proxy-rim`, `proxy-fixed-mass`): the proxy runs in the haptic process and is streamed as the target with a feedforward force (`-force`, clamped at `--feedforward-cap`).

## Key files
| File | Role |
|------|------|
| [src/fr3_haptic/teleop.py](src/fr3_haptic/teleop.py) | Entry point: arguments, setup, run, logging |
| [src/fr3_haptic/session.py](src/fr3_haptic/session.py) | `CommandLoop`, `RimModelLoop` |
| [src/fr3_haptic/plant.py](src/fr3_haptic/plant.py) | The real FR3 as a `haptic_teleop` plant; `freeze()` holds the robot |
| [src/fr3_haptic/links.py](src/fr3_haptic/links.py) | Simulated delays per link, 5G trace replay |
| [src/fr3_haptic/adapters/model_estimator_adapter.py](src/fr3_haptic/adapters/model_estimator_adapter.py) | Pinocchio dynamics; produces `DynModel` from live robot state |
| [configs/teleop.yaml](configs/teleop.yaml) | Defaults; every key is a CLI flag's `dest` |
| [external/adl-python/packages/pyrim/src/pyrim/core/](../../external/adl-python/packages/pyrim/src/pyrim/core/) | `RIM`, `RIMCalculator`, `RIMIntegrator`, `InterfaceFrame`, `DynModel` |

## Safety-relevant ordering in `fr3_teleop`
- Arguments are checked before the robot moves.
- Target streaming is enabled before the controller switch, so no stale target reaches the new controller.
- Forces are off unless `--force`.
- A setup that fails or is interrupted sends a freeze target and releases what it created (`_SetupUndo`); during the run, the `finally` blocks do.
- The haptic watchdog freezes the robot when plant samples go stale (`--plant-max-age-ms`).

## Key tuning parameters
- `contact_surface`: height of the physical surface on the interface axis, robot base frame; must be set for each setup (proxy methods).
- `kv` / `dv`: coupling stiffness and damping.
- `force_gain`, `max_i3_force`: force scale and clamp at the handle.
