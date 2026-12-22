#!/usr/bin/env python3
"""Headless RTX 3050m (4 GB VRAM) Pre-Training & Release Hardware Gate for Cairn Motif-4B (`Qwen3.5-4B`).

Verifies on real consumer 4 GB hardware (`llama.cpp b13559+ CUDA 13.5`):
1. Dedicated VRAM + dGPU-LUID-isolated Windows WDDM Shared GPU Memory Δ (`true_full_gpu` = Δ < 128 MiB)
   across `4K` and `8K` `Q8_0` KV cache profiles with Flash Attention (`-fa on`).
2. Decode speed (`tok/s`) on scratch generation & reasoning traces.
3. Exact 6-probe Blind Thinking suite (`eval_motif_4b.py`) -> Quantization Retention (`QR_q`) vs FP16.
4. Full 12-task `cairn-motif-ui` Chrome Playwright + `tsc` + `vite` + WCAG + anti-slop baseline!
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


def query_dgpu_memory_mib() -> dict[str, float]:
    """Query Dedicated VRAM (nvidia-smi) and dGPU-isolated Windows WDDM Shared GPU Memory."""
    dedicated = 0.0
    shared = 0.0
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            dedicated = float(proc.stdout.strip().splitlines()[0].split(",")[0].strip())
    except Exception:
        pass

    if os.name == "nt":
        try:
            # Isolate the discrete GPU LUID (the adapter with maximum Dedicated Usage) so iGPU RAM never pollutes Shared Δ!
            ps_cmd = (
                "$ded = (Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples | "
                "Sort-Object CookedValue -Descending | Select-Object -First 1; "
                "if ($ded) { "
                "  $inst = $ded.InstanceName; "
                "  $shr = (Get-Counter \"\\GPU Adapter Memory($inst)\\Shared Usage\" -ErrorAction SilentlyContinue).CounterSamples | "
                "  Select-Object -First 1 -ExpandProperty CookedValue; "
                "  if ($null -ne $shr) { [math]::Round($shr / 1MB, 1) } else { 0 } "
                "} else { 0 }"
            )
            proc = subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_cmd],
                capture_output=True,
                text=True,
                timeout=8,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                shared = float(proc.stdout.strip().replace(",", "."))
        except Exception:
            pass
    return {"dedicated_mib": round(dedicated, 1), "shared_mib": round(shared, 1)}


class PeakGpuMemoryMonitor:
    def __init__(self, interval_sec: float = 0.75) -> None:
        self._interval = interval_sec
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.baseline = {"dedicated_mib": 0.0, "shared_mib": 0.0}
        self.peak_dedicated_mib = 0.0
        self.peak_shared_mib = 0.0
        self.samples = 0

    def start(self) -> None:
        self.baseline = query_dgpu_memory_mib()
        self.peak_dedicated_mib = self.baseline["dedicated_mib"]
        self.peak_shared_mib = self.baseline["shared_mib"]
        self.samples = 1
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.is_set():
            snap = query_dgpu_memory_mib()
            self.peak_dedicated_mib = max(self.peak_dedicated_mib, snap["dedicated_mib"])
            self.peak_shared_mib = max(self.peak_shared_mib, snap["shared_mib"])
            self.samples += 1
            self._stop.wait(self._interval)

    def stop(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
        snap = query_dgpu_memory_mib()
        self.peak_dedicated_mib = max(self.peak_dedicated_mib, snap["dedicated_mib"])
        self.peak_shared_mib = max(self.peak_shared_mib, snap["shared_mib"])
        ded_delta = round(self.peak_dedicated_mib - self.baseline["dedicated_mib"], 1)
        shr_delta = round(self.peak_shared_mib - self.baseline["shared_mib"], 1)
        return {
            "baseline_dedicated_mib": self.baseline["dedicated_mib"],
            "peak_dedicated_mib": round(self.peak_dedicated_mib, 1),
            "dedicated_delta_mib": ded_delta,
            "baseline_shared_mib": self.baseline["shared_mib"],
            "peak_shared_mib": round(self.peak_shared_mib, 1),
            "shared_delta_mib": shr_delta,
            "true_full_gpu": shr_delta < 128.0,
            "samples": self.samples,
        }


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def wait_server_ready(base_url: str, proc: subprocess.Popen[str], timeout_sec: int = 120) -> None:
    deadline = time.time() + timeout_sec
    health_url = base_url.rstrip("/") + "/health"
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited early with rc={proc.returncode}")
        try:
            with urllib.request.urlopen(health_url, timeout=3) as resp:
                if resp.status == 200:
                    data = json.loads(resp.read().decode("utf-8"))
                    if data.get("status") == "ok":
                        return
        except Exception:
            pass
        time.sleep(1.0)
    raise TimeoutError(f"llama-server did not become healthy within {timeout_sec}s")


def run_speed_probe(base_url: str, model_name: str, reasoning_on: bool = True) -> dict[str, Any]:
    endpoint = base_url.rstrip("/") + "/v1/chat/completions"
    payload: dict[str, Any] = {
        "model": model_name,
        "messages": [
            {
                "role": "user",
                "content": "Write a concise, clean Python function `merge_intervals(intervals)` with edge cases handled.",
            }
        ],
        "max_tokens": 512,
        "temperature": 0.0,
        "stream": False,
    }
    if not reasoning_on:
        payload["chat_template_kwargs"] = {"enable_thinking": False}
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": "Bearer local-no-key"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=180) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    dt = max(1e-6, time.perf_counter() - t0)
    timings = body.get("timings") or {}
    usage = body.get("usage") or {}
    msg = ((body.get("choices") or [{}])[0]).get("message") or {}
    return {
        "completion_tokens": int(usage.get("completion_tokens") or 0),
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "prompt_per_second": round(float(timings.get("prompt_per_second") or 0.0), 2),
        "predicted_per_second": round(float(timings.get("predicted_per_second") or 0.0), 2),
        "wall_sec": round(dt, 2),
        "has_reasoning_content": bool(msg.get("reasoning_content")),
        "content_chars": len(str(msg.get("content") or "")),
    }


def main() -> int:
    p = argparse.ArgumentParser(description="Local RTX 3050m 4 GB Gate for Qwen3.5-4B / Motif-4B GGUF")
    p.add_argument("--llama-server", required=True)
    p.add_argument("--gguf", required=True)
    p.add_argument("--alias", default="Qwen3.5-4B-Q4_K_M")
    p.add_argument("--ctx", type=int, default=8192)
    p.add_argument("--kv-type", default="q8_0")
    p.add_argument("--ngl", type=int, default=99)
    p.add_argument("--reasoning-budget", type=int, default=-1, help="-1 unrestricted, or e.g. 1024")
    p.add_argument("--run-motif-eval", action="store_true")
    p.add_argument("--run-ui-eval", action="store_true")
    p.add_argument("--ui-repo", default=r"c:\WorkSpace\LLM\cairn-org\cairn-motif-ui")
    p.add_argument("--ui-repair-turns", type=int, default=1)
    p.add_argument("--out-dir", default="artifacts/local_rtx3050m_gate")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    port = find_free_port()
    base_url = f"http://127.0.0.1:{port}"

    cmd = [
        args.llama_server,
        "-m",
        args.gguf,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-ngl",
        str(args.ngl),
        "-c",
        str(args.ctx),
        "-np",
        "1",
        "-b",
        "128",
        "-ub",
        "64",
        "-fa",
        "on",
        "-ctk",
        args.kv_type,
        "-ctv",
        args.kv_type,
        "--reasoning",
        "on",
        "--reasoning-format",
        "deepseek",
        "--reasoning-budget",
        str(args.reasoning_budget),
    ]
    print("[server]", " ".join(cmd), flush=True)

    mon = PeakGpuMemoryMonitor(interval_sec=0.75)
    mon.start()
    srv_log = (out_dir / "llama_server.log").open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=srv_log, stderr=subprocess.STDOUT, text=True)
    report: dict[str, Any] = {
        "alias": args.alias,
        "gguf": str(args.gguf),
        "gguf_gib": round(Path(args.gguf).stat().st_size / (1024**3), 3),
        "ctx": args.ctx,
        "kv_type": args.kv_type,
        "ngl": args.ngl,
        "reasoning_budget": args.reasoning_budget,
    }
    try:
        wait_server_ready(base_url, proc, timeout_sec=120)
        time.sleep(1.5)
        report["vram_after_load"] = query_dgpu_memory_mib()
        print("[loaded] VRAM:", report["vram_after_load"], flush=True)

        report["speed_probe_thinking"] = run_speed_probe(base_url, args.alias, reasoning_on=True)
        print("[probe thinking]", report["speed_probe_thinking"], flush=True)

        if args.run_motif_eval:
            eval_script = Path(__file__).resolve().parent / "eval_motif_4b.py"
            eval_json = out_dir / "eval_motif_4b_local.json"
            subprocess.run(
                [
                    sys.executable,
                    str(eval_script),
                    "--openai-base-url",
                    base_url + "/v1",
                    "--model",
                    args.alias,
                    "--alias",
                    args.alias,
                    "--max-new-tokens",
                    "2048",
                    "--out-json",
                    str(eval_json),
                ],
                check=True,
            )
            report["motif_4b_eval"] = json.loads(eval_json.read_text(encoding="utf-8"))

        if args.run_ui_eval:
            ui_script = Path(args.ui_repo) / "scripts" / "eval_ui.py"
            ui_out = out_dir / "motif_ui_eval"
            subprocess.run(
                [
                    sys.executable,
                    str(ui_script),
                    "--openai-base-url",
                    base_url + "/v1",
                    "--models",
                    args.alias,
                    "--model-alias",
                    args.alias,
                    "--max-new-tokens",
                    "4096",
                    "--repair-turns",
                    str(args.ui_repair_turns),
                    "--out-dir",
                    str(ui_out),
                ],
                check=True,
            )
            report["motif_ui_eval"] = json.loads((ui_out / "summary.json").read_text(encoding="utf-8"))
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
        srv_log.close()
        report["peak_vram_summary"] = mon.stop()

    out_json = out_dir / "local_rtx3050m_gate.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n[done] Peak VRAM:", json.dumps(report["peak_vram_summary"]), flush=True)
    print(f"[saved] {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
