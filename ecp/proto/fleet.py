"""Provider processes on one machine.

Provider i listens on 127.0.0.1:(base_port + i) and keeps its fragments in
<data_root>/p<i>. crash() kills processes with SIGKILL and restart() starts them
again on the same port and directory, so stored fragments survive. pause() and
resume() send SIGSTOP and SIGCONT: a paused provider still accepts connections
but never answers, like a hung machine. Network emulation set with set_net()
is applied again after a restart; behaviour maps and counters are not.
"""

from __future__ import annotations

import http.client
import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HOST = "127.0.0.1"


def busy_ports(base: int, count: int) -> list:
    """Ports in [base, base + count) that cannot be bound on 127.0.0.1."""
    busy = []
    for port in range(base, base + count):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((HOST, port))
            except OSError:
                busy.append(port)
    return busy


class Fleet:
    def __init__(self, m: int, base_port: int, data_root, log_dir=None, ready_timeout: float = 30.0):
        if m < 1 or base_port < 1024 or base_port + m > 65536:
            raise ValueError("need m >= 1 and ports within [1024, 65535]")
        self.m = m
        self.base_port = base_port
        self.data_root = Path(data_root)
        self.log_dir = Path(log_dir) if log_dir else None
        self.ready_timeout = ready_timeout
        self.procs = {}
        self.paused = set()
        self.net = {}

    def port(self, i: int) -> int:
        return self.base_port + i

    def endpoints(self) -> dict:
        return {i: (HOST, self.port(i)) for i in range(self.m)}

    def start(self) -> None:
        busy = busy_ports(self.base_port, self.m)
        if busy:
            raise RuntimeError(f"ports already in use: {busy[:8]}; choose another --base-port")
        self.data_root.mkdir(parents=True, exist_ok=True)
        if self.log_dir is not None:
            self.log_dir.mkdir(parents=True, exist_ok=True)
        for i in range(self.m):
            self._spawn(i)
        self._wait_ready(range(self.m))

    def _spawn(self, i: int) -> None:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        log = subprocess.DEVNULL
        if self.log_dir is not None:
            log = open(self.log_dir / f"provider_{i:03d}.log", "ab")
        try:
            self.procs[i] = subprocess.Popen(
                [sys.executable, "-m", "ecp.proto.provider", "--port", str(self.port(i)),
                 "--dir", str(self.data_root / f"p{i:03d}")],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=log,
                env=env, cwd=str(ROOT))
        finally:
            if log is not subprocess.DEVNULL:
                log.close()

    def request(self, i: int, method: str, path: str, body=None, headers=None, timeout: float = 10.0):
        conn = http.client.HTTPConnection(HOST, self.port(i), timeout=timeout)
        try:
            conn.request(method, path, body=body, headers=headers or {})
            resp = conn.getresponse()
            return resp.status, resp.read()
        finally:
            conn.close()

    def _health_pid(self, i: int):
        try:
            status, body = self.request(i, "GET", "/health", timeout=0.5)
        except (OSError, http.client.HTTPException):
            return None
        if status == 200 and body.startswith(b"ok "):
            return int(body.split()[1])
        return None

    def _wait_ready(self, ids) -> None:
        pending = set(ids)
        deadline = time.monotonic() + self.ready_timeout
        while pending:
            for i in sorted(pending):
                proc = self.procs[i]
                if proc.poll() is not None:
                    raise RuntimeError(f"provider {i} exited with code {proc.returncode}")
                if self._health_pid(i) == proc.pid:
                    pending.discard(i)
            if pending:
                if time.monotonic() > deadline:
                    raise RuntimeError(f"providers not ready: {sorted(pending)[:8]}")
                time.sleep(0.02)

    def post_json(self, i: int, path: str, obj) -> None:
        status, _ = self.request(i, "POST", path, body=json.dumps(obj).encode(),
                                 headers={"Content-Type": "application/json"})
        if status != 200:
            raise RuntimeError(f"provider {i} answered {status} to {path}")

    def set_modes(self, i: int, objects: dict, default: str = "honest") -> None:
        self.post_json(i, "/mode", {"default": default, "objects": objects})

    def clear(self, ids=None) -> None:
        for i in (range(self.m) if ids is None else ids):
            self.post_json(i, "/clear", {})

    def wipe(self, ids) -> None:
        """Delete the providers' fragments while they keep running (permanent loss)."""
        self.clear(list(ids))

    def set_net(self, i: int, delay_ms: float = 0.0, jitter_ms: float = 0.0, rate_bps: float = 0.0) -> None:
        """Delay (+- jitter) before each fragment response and a send rate limit (0 = none)."""
        spec = {"delay_ms": float(delay_ms), "jitter_ms": float(jitter_ms), "rate_bps": float(rate_bps)}
        self.post_json(i, "/net", spec)
        if any(spec.values()):
            self.net[i] = spec
        else:
            self.net.pop(i, None)

    def reset_stats(self, ids=None) -> None:
        for i in (range(self.m) if ids is None else ids):
            self.post_json(i, "/stats/reset", {})

    def stats(self, ids=None) -> dict:
        """Sum of the providers' counters (fragment responses only)."""
        total = {}
        for i in (range(self.m) if ids is None else ids):
            status, body = self.request(i, "GET", "/stats")
            if status != 200:
                raise RuntimeError(f"provider {i} answered {status} to /stats")
            for key, value in json.loads(body).items():
                total[key] = total.get(key, 0) + value
        return total

    def crash(self, ids) -> None:
        ids = list(ids)
        for i in ids:
            self.procs[i].kill()
        for i in ids:
            self.procs[i].wait()
        self.paused.difference_update(ids)

    def restart(self, ids) -> None:
        ids = list(ids)
        for i in ids:
            if self.procs[i].poll() is None:
                raise RuntimeError(f"provider {i} is still running")
            self._spawn(i)
        self._wait_ready(ids)
        for i in ids:
            if i in self.net:
                self.post_json(i, "/net", self.net[i])

    def pause(self, ids) -> None:
        for i in ids:
            os.kill(self.procs[i].pid, signal.SIGSTOP)
            self.paused.add(i)

    def resume(self, ids) -> None:
        ids = list(ids)
        for i in ids:
            os.kill(self.procs[i].pid, signal.SIGCONT)
            self.paused.discard(i)
        self._wait_ready(ids)

    def close(self) -> None:
        for proc in self.procs.values():
            if proc.poll() is None:
                try:
                    proc.kill()
                except OSError:
                    pass
        for proc in self.procs.values():
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
        self.procs.clear()
        self.paused.clear()

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.close()
