"""The process behind `arm_client.recording.ProcessRecording` (``python -m arm_client.recorder_process FD``).

Protocol on the socket ``FD`` (a `multiprocessing.connection.Connection`), pickled tuples:

- in: the `ProcessRecording` arguments (a dict), then ``("log", stream, values, monotonic_time)``
  samples, then ``("stop",)``;
- out: ``("ready", run_dir, t0)`` once subscribed, ``("stopped", counts)`` once written, or
  ``("error", message)``.

If the caller goes away without ``stop`` (crash, kill), the run is closed and written all the same.
"""

from __future__ import annotations

import gc
import os
import signal
import sys
import threading
import time
import traceback
from multiprocessing.connection import Connection

FIRST_MESSAGE_TIMEOUT_S = 5.0  # "ready" once every topic has delivered, waiting at most this long
DISCOVERY_S = 2.0  # ... or this long if the topics still waiting have no publisher


def main(fd: int) -> int:
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # stopped by the caller, never by Ctrl-C
    conn = Connection(fd)
    try:
        args = conn.recv()
    except EOFError:
        return 1
    try:
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.signals import SignalHandlerOptions

        from arm_client.recording import Recording

        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        node = rclpy.create_node(f"recorder_{os.getpid()}", namespace=args["namespace"])
        executor = SingleThreadedExecutor()
        executor.add_node(node)
        spinning = threading.Event()
        spinning.set()

        def spin() -> None:
            while spinning.is_set():
                executor.spin_once(timeout_sec=0.05)

        run = Recording(
            node,
            args["topics"],
            name=args["name"],
            output_dir=args["output_dir"],
            rate_hz=args["rate_hz"],
            notes=args["notes"],
            metadata={**args["metadata"], "recorded_by": "process"},
        )
        run.start()
        thread = threading.Thread(target=spin, daemon=True)
        thread.start()
        # A new process discovers the publishers anew: some topics flow 1-2 s after others (the
        # robot state, the pose and the wrench from the robot, 2026-12-17). Start once every topic
        # has delivered, or once the remaining ones have no publisher (nobody sends them).
        started = time.monotonic()
        while True:
            waiting = [t for t in run.topics if run.counts[t.stream] == 0]
            waited = time.monotonic() - started
            if not waiting or waited > FIRST_MESSAGE_TIMEOUT_S:
                break
            if waited > DISCOVERY_S and all(node.count_publishers(t.topic) == 0 for t in waiting):
                break
            time.sleep(0.01)
        gc.freeze()  # the imports and the setup: never scanned again
        conn.send(("ready", str(run.run_dir) if run.run_dir else None, run.t0))
    except Exception:  # noqa: BLE001 - reported to the caller
        conn.send(("error", traceback.format_exc()))
        return 1

    reply = None
    try:
        while True:
            try:
                message = conn.recv()
            except EOFError:  # the caller is gone: close the run all the same
                break
            if message[0] == "log":
                _, stream, values, at = message
                run.log(stream, values, at=at)
            elif message[0] == "stop":
                break
        run.stop()
        reply = ("stopped", dict(run.counts))
    except Exception:  # noqa: BLE001 - reported to the caller
        reply = ("error", traceback.format_exc())
    finally:
        spinning.clear()
        thread.join(timeout=1.0)
        try:
            if reply is not None:
                conn.send(reply)
        except OSError:
            pass
        node.destroy_node()
        rclpy.try_shutdown()
    return 0 if reply and reply[0] == "stopped" else 1


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1])))
