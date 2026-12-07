"""One storage provider: an HTTP server on 127.0.0.1 that keeps fragments on disk.

Run as  python -m ecp.proto.provider --port P --dir D

Endpoints
  GET  /health        200 "ok <pid>"
  PUT  /frag/<obj>    store a fragment; headers X-Index, X-N, X-Proof (hex)
  PUT  /decoy/<obj>   store another fragment of the same object (for "duplicate")
  GET  /frag/<obj>    200 with the fragment and headers X-Index, X-Proof; 404 if absent
  POST /mode          JSON {"default": mode, "objects": {obj: mode}}; replaces the behaviour map
  POST /clear         delete every stored fragment and reset the behaviour map
  POST /net           JSON {"delay_ms": d, "jitter_ms": j, "rate_bps": b}: before answering a
                      fragment request wait d +- j ms, then send at most b bytes per second
                      (0 = no limit); emulates a wide-area link on one machine
  GET  /stats         JSON counters: fragment requests, bytes handed to the socket for all
                      responses (status line, headers with proofs, bodies), failed writes
  POST /stats/reset   zero the counters

Behaviour when serving GET /frag/<obj>:
  honest       the stored fragment
  corrupt      the stored fragment with one byte flipped
  wrong_index  the stored fragment and its proof, announced under the next index
  duplicate    the decoy: a valid fragment of another index, with its own proof
  missing      404, as if the fragment had been lost
Fragments survive a restart; the behaviour map, network settings and counters
live in memory and do not.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

MODES = ("honest", "corrupt", "wrong_index", "duplicate", "missing")
KINDS = ("frag", "decoy")
OBJ_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
PROOF_RE = re.compile(r"^(?:[0-9a-f]{64})*$")
MAX_BODY = 64 << 20
MAX_CONTROL = 4 << 20
PACE_CHUNK = 16 << 10


class ProviderServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 256   # a paused provider still accepts this many connections

    def __init__(self, addr, root: Path):
        self.root = Path(root)
        for kind in KINDS:
            (self.root / kind).mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.default_mode = "honest"
        self.modes = {}
        self.net = {"delay_ms": 0.0, "jitter_ms": 0.0, "rate_bps": 0.0}
        self.stats = {"get_requests": 0, "bytes_out": 0, "bytes_attempted": 0, "write_errors": 0}
        self.rand = random.Random(os.getpid())
        super().__init__(addr, Handler)

    def count(self, **delta) -> None:
        with self.lock:
            for key, value in delta.items():
                self.stats[key] += value

    def handle_error(self, request, client_address):
        if isinstance(sys.exc_info()[1], OSError):   # the client went away
            return
        super().handle_error(request, client_address)


class _CountingWriter:
    """Counts the bytes a fragment response hands to its socket."""

    def __init__(self, raw, handler):
        self._raw, self._handler = raw, handler

    def write(self, data):
        server = self._handler.server
        counting = self._handler.counting
        if counting:
            server.count(bytes_attempted=len(data))
        try:
            written = self._raw.write(data)
        except OSError:
            if counting:
                server.count(write_errors=1)
            raise
        if counting:
            server.count(bytes_out=len(data) if written is None else written)
        return written

    def __getattr__(self, name):
        return getattr(self._raw, name)


class Handler(BaseHTTPRequestHandler):
    server_version = "ecp-provider/1"
    protocol_version = "HTTP/1.0"   # one request per connection
    timeout = 30

    def setup(self):
        super().setup()
        self.counting = False      # set for fragment responses only
        self.wfile = _CountingWriter(self.wfile, self)

    def log_message(self, fmt, *args):
        pass

    def _send(self, code: int, body: bytes = b"", headers=None, paced: bool = False) -> None:
        rate = self.server.net["rate_bps"] if paced else 0.0
        try:
            self.send_response(code)
            for key, value in (headers or {}).items():
                self.send_header(key, value)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if body and rate > 0:
                for i in range(0, len(body), PACE_CHUNK):
                    piece = body[i:i + PACE_CHUNK]
                    self.wfile.write(piece)
                    time.sleep(len(piece) / rate)
            elif body:
                self.wfile.write(body)
        except OSError:
            pass

    def _target(self):
        parts = self.path.split("/")
        if len(parts) != 3 or parts[0] or parts[1] not in KINDS or not OBJ_RE.match(parts[2]):
            return None
        return parts[1], parts[2]

    def _files(self, kind: str, obj: str):
        base = self.server.root / kind
        return base / f"{obj}.bin", base / f"{obj}.json"

    def do_GET(self):
        if self.path == "/health":
            return self._send(200, f"ok {os.getpid()}".encode())
        if self.path == "/stats":
            with self.server.lock:
                stats = dict(self.server.stats)
            return self._send(200, json.dumps(stats).encode(), {"Content-Type": "application/json"})
        target = self._target()
        if target is None or target[0] != "frag":
            return self._send(404)
        obj = target[1]
        with self.server.lock:
            mode = self.server.modes.get(obj, self.server.default_mode)
            net = dict(self.server.net)
            jitter = self.server.rand.uniform(-1.0, 1.0) * net["jitter_ms"]
        self.server.count(get_requests=1)
        self.counting = True
        if net["delay_ms"] > 0 or jitter > 0:
            time.sleep(max(0.0, net["delay_ms"] + jitter) / 1e3)
        if mode == "missing":
            return self._send(404)
        data_file, meta_file = self._files("decoy" if mode == "duplicate" else "frag", obj)
        try:
            meta = json.loads(meta_file.read_text())
            data = data_file.read_bytes()
        except (OSError, ValueError):
            return self._send(404)
        index = int(meta["index"])
        if mode == "corrupt" and data:
            flipped = bytearray(data)
            flipped[(7919 * index) % len(flipped)] ^= 0xFF
            data = bytes(flipped)
        elif mode == "wrong_index":
            index = (index + 1) % int(meta["n"])
        self._send(200, data, {"Content-Type": "application/octet-stream",
                               "X-Index": str(index), "X-Proof": meta["proof"]}, paced=True)

    def do_PUT(self):
        target = self._target()
        if target is None:
            return self._send(404)
        try:
            length = int(self.headers.get("Content-Length", ""))
            index = int(self.headers.get("X-Index", ""))
            n = int(self.headers.get("X-N", ""))
        except ValueError:
            return self._send(400)
        proof = self.headers.get("X-Proof", "")
        if not (0 <= length <= MAX_BODY and 0 <= index < n <= 256 and PROOF_RE.match(proof)):
            return self._send(400)
        data = self.rfile.read(length)
        if len(data) != length:
            return self._send(400)
        data_file, meta_file = self._files(*target)
        tmp = data_file.parent / (data_file.name + ".tmp")
        tmp.write_bytes(data)
        os.replace(tmp, data_file)
        tmp = meta_file.parent / (meta_file.name + ".tmp")
        tmp.write_text(json.dumps({"index": index, "n": n, "proof": proof}))
        os.replace(tmp, meta_file)
        self._send(200, b"ok")

    def do_POST(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            return self._send(400)
        if not 0 <= length <= MAX_CONTROL:
            return self._send(400)
        body = self.rfile.read(length) if length else b""
        if self.path == "/mode":
            try:
                spec = json.loads(body or b"{}")
                default = spec.get("default", "honest")
                objects = dict(spec.get("objects", {}))
            except (ValueError, AttributeError, TypeError):
                return self._send(400)
            if default not in MODES or any(mode not in MODES or not OBJ_RE.match(str(obj))
                                           for obj, mode in objects.items()):
                return self._send(400)
            with self.server.lock:
                self.server.default_mode = default
                self.server.modes = objects
            return self._send(200, b"ok")
        if self.path == "/net":
            try:
                spec = json.loads(body or b"{}")
                net = {key: float(spec.get(key, 0.0)) for key in ("delay_ms", "jitter_ms", "rate_bps")}
            except (ValueError, AttributeError, TypeError):
                return self._send(400)
            if min(net.values()) < 0:
                return self._send(400)
            with self.server.lock:
                self.server.net = net
            return self._send(200, b"ok")
        if self.path == "/stats/reset":
            with self.server.lock:
                self.server.stats = {key: 0 for key in self.server.stats}
            return self._send(200, b"ok")
        if self.path == "/clear":
            with self.server.lock:
                self.server.default_mode = "honest"
                self.server.modes = {}
                for kind in KINDS:
                    shutil.rmtree(self.server.root / kind, ignore_errors=True)
                    (self.server.root / kind).mkdir(parents=True, exist_ok=True)
            return self._send(200, b"ok")
        return self._send(404)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="storage provider for the E5 prototype")
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--dir", required=True, help="directory that keeps this provider's fragments")
    ap.add_argument("--host", default="127.0.0.1")
    args = ap.parse_args(argv)
    server = ProviderServer((args.host, args.port), Path(args.dir))
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
