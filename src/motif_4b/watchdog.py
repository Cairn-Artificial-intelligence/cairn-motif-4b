"""In-container stage watchdog preventing silent hangs and idle-GPU quota burn."""

from __future__ import annotations

import os
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Any


def _query_gpu_util_and_mem_mb() -> tuple[int, int] | None:
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        if not out:
            return None
        first = out.splitlines()[0].split(",")
        return int(first[0].strip()), int(first[1].strip())
    except Exception:
        return None


def _dump_diagnostics(name: str, reason: str) -> None:
    print(f"\n[WATCHDOG KILL] Stage={name!r} reason={reason}", flush=True)
    if os.name != "nt":
        try:
            print(
                subprocess.check_output(["nvidia-smi"], text=True, timeout=5, stderr=subprocess.STDOUT),
                flush=True,
            )
        except Exception:
            pass
        try:
            print(
                subprocess.check_output(["ps", "-ef"], text=True, timeout=5, stderr=subprocess.STDOUT),
                flush=True,
            )
        except Exception:
            pass


def _kill_process_tree(proc: subprocess.Popen[Any]) -> None:
    if proc.poll() is not None:
        return
    try:
        if os.name != "nt":
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def run_stage_with_watchdog(
    name: str,
    cmd: list[str],
    *,
    cwd: str | Path | None = None,
    env: dict[str, str] | None = None,
    stage_timeout_sec: float = 3600.0,
    silence_timeout_sec: float = 600.0,
    check_gpu_idle: bool = False,
    gpu_grace_sec: float = 300.0,
    gpu_idle_kill_sec: float = 240.0,
    poll_interval_sec: float | None = None,
) -> float:
    """Execute a subprocess stage with live output streaming and hard kill watchdogs.

    Kills the entire process group and raises `RuntimeError` if:
      1. Total elapsed time exceeds `stage_timeout_sec`, OR
      2. No stdout/stderr line arrives for `silence_timeout_sec`, OR
      3. `check_gpu_idle=True` and after `gpu_grace_sec`, GPU reports 0% util & <500 MiB
         continuously for `gpu_idle_kill_sec`.
    """
    print(
        f"\n[stage:start] {name} | timeout={stage_timeout_sec:.0f}s "
        f"silence={silence_timeout_sec:.0f}s gpu_watch={check_gpu_idle}",
        flush=True,
    )
    print("[cmd]", " ".join(str(x) for x in cmd), flush=True)

    popen_kwargs: dict[str, Any] = {
        "cwd": str(cwd) if cwd is not None else None,
        "env": env if env is not None else dict(os.environ),
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
        "text": True,
        "bufsize": 1,
    }
    if os.name != "nt":
        popen_kwargs["start_new_session"] = True

    start_ts = time.monotonic()
    last_output_ts = start_ts
    lock = threading.Lock()
    stop_evt = threading.Event()
    kill_reason: list[str] = []
    poll_dt = (
        float(poll_interval_sec)
        if poll_interval_sec is not None
        else min(20.0, max(0.2, silence_timeout_sec / 4.0))
    )

    proc = subprocess.Popen([str(x) for x in cmd], **popen_kwargs)

    def _monitor() -> None:
        idle_since: float | None = None
        while not stop_evt.wait(poll_dt):
            if proc.poll() is not None:
                return
            now = time.monotonic()
            elapsed = now - start_ts
            with lock:
                silent = now - last_output_ts

            if elapsed > stage_timeout_sec:
                reason = f"stage_timeout ({elapsed:.1f}s > {stage_timeout_sec:.1f}s)"
                kill_reason.append(reason)
                _dump_diagnostics(name, reason)
                _kill_process_tree(proc)
                return

            if silent > silence_timeout_sec:
                reason = f"silence_timeout ({silent:.1f}s > {silence_timeout_sec:.1f}s)"
                kill_reason.append(reason)
                _dump_diagnostics(name, reason)
                _kill_process_tree(proc)
                return

            if check_gpu_idle and elapsed > gpu_grace_sec:
                snap = _query_gpu_util_and_mem_mb()
                if snap is not None:
                    util, mem_mb = snap
                    if util == 0 and mem_mb < 500:
                        if idle_since is None:
                            idle_since = now
                        elif (now - idle_since) >= gpu_idle_kill_sec:
                            reason = (
                                f"gpu_idle_timeout (util=0% mem={mem_mb}MiB "
                                f"for {now - idle_since:.0f}s)"
                            )
                            kill_reason.append(reason)
                            _dump_diagnostics(name, reason)
                            _kill_process_tree(proc)
                            return
                    else:
                        idle_since = None

    mon_thread = threading.Thread(target=_monitor, daemon=True)
    mon_thread.start()
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            with lock:
                last_output_ts = time.monotonic()
            print(line, end="", flush=True)
        rc = proc.wait(timeout=30)
    finally:
        stop_evt.set()
        mon_thread.join(timeout=5.0)
        if proc.stdout is not None:
            try:
                proc.stdout.close()
            except Exception:
                pass

    elapsed_total = round(time.monotonic() - start_ts, 1)
    if kill_reason:
        raise RuntimeError(f"Stage '{name}' killed by watchdog after {elapsed_total}s: {kill_reason[0]}")
    if rc != 0:
        raise subprocess.CalledProcessError(rc, cmd)
    print(f"[stage:done] {name} in {elapsed_total:.1f}s", flush=True)
    return elapsed_total
