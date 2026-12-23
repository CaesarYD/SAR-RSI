"""Managed subprocess execution and read-only structured monitoring."""

from __future__ import annotations

import json
import os
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path


ANOMALY_PATTERNS = {
    "cuda_oom": "cuda out of memory",
    "traceback": "traceback (most recent call last)",
    "nan": "nan",
    "infinite": " inf",
}


@dataclass(frozen=True)
class ManagedRunResult:
    returncode: int
    elapsed_seconds: float
    gpu_hours: float
    log_path: str
    anomalies: tuple[str, ...]
    timed_out: bool = False


class StructuredRunMonitor:
    def __init__(self, events_path: str | Path):
        self.events_path = Path(events_path)
        self.events_path.parent.mkdir(parents=True, exist_ok=True)
        self.seen_anomalies: set[str] = set()

    def emit(self, event: str, **payload):
        record = {"timestamp": time.time(), "event": event, **payload}
        with self.events_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")

    def inspect_tail(self, log_path: Path, tail_bytes: int = 32768):
        if not log_path.is_file():
            return
        with log_path.open("rb") as stream:
            stream.seek(max(0, log_path.stat().st_size - tail_bytes))
            text = stream.read().decode("utf-8", errors="replace").lower()
        for name, pattern in ANOMALY_PATTERNS.items():
            if pattern in text and name not in self.seen_anomalies:
                self.seen_anomalies.add(name)
                self.emit("anomaly_detected", anomaly=name)


def run_managed_process(command: list[str], cwd: str | Path, log_path: str | Path,
                        gpu_count: int, state_store=None, experiment_id: str = "",
                        poll_seconds: float = 60.0, env: dict | None = None,
                        timeout_seconds: float | None = None) -> ManagedRunResult:
    """Run one experiment process and monitor it without mutating research evidence."""
    cwd = Path(cwd).resolve()
    log_path = Path(log_path).resolve()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    monitor = StructuredRunMonitor(log_path.with_name("monitor_events.jsonl"))
    started = time.monotonic()
    process_env = os.environ.copy()
    if env:
        process_env.update({str(key): str(value) for key, value in env.items()})
    timed_out = False
    with log_path.open("a", encoding="utf-8", buffering=1) as log:
        process = subprocess.Popen(
            command, cwd=str(cwd), stdout=log, stderr=subprocess.STDOUT,
            env=process_env, text=True)
        if state_store is not None:
            state_store.set_active_job(process.pid, command, log_path, experiment_id)
        monitor.emit("process_started", pid=process.pid, command=command,
                     experiment_id=experiment_id)
        while True:
            returncode = process.poll()
            monitor.inspect_tail(log_path)
            if returncode is not None:
                break
            if (timeout_seconds is not None
                    and time.monotonic() - started >= float(timeout_seconds)):
                timed_out = True
                monitor.seen_anomalies.add("timeout")
                monitor.emit("timeout", pid=process.pid,
                             timeout_seconds=timeout_seconds)
                process.terminate()
                try:
                    returncode = process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    returncode = process.wait()
                break
            monitor.emit("heartbeat", pid=process.pid, log_bytes=log_path.stat().st_size)
            time.sleep(max(0.05, float(poll_seconds)))
    elapsed = time.monotonic() - started
    gpu_hours = elapsed / 3600.0 * max(0, int(gpu_count))
    monitor.emit("process_finished", pid=process.pid, returncode=returncode,
                 elapsed_seconds=elapsed, gpu_hours=gpu_hours)
    if state_store is not None:
        state_store.clear_active_job(returncode, gpu_hours)
    return ManagedRunResult(
        int(returncode), elapsed, gpu_hours, str(log_path),
        tuple(sorted(monitor.seen_anomalies)), timed_out)
