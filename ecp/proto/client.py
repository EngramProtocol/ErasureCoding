"""Upload and retrieval of one erasure-coded object.

make_object() encodes a payload into n fragments and commits to them with a
Merkle root. Fragment j goes to provider holders[j] together with its proof;
the manifest keeps the root, the payload hash and the holder of each index.

retrieve() asks holders for their fragments and decodes from k accepted ones:
  lazy   ask the holders of fragments 0..k-1 first (the data fragments, so no
         parity decoding is needed when all of them answer) and ask the next
         holder each time a request fails or a fragment is rejected
  eager  ask all n holders at once and cancel what is still open once k
         fragments are accepted
With verification a fragment is accepted only if its proof checks against the
root at the announced index and that index is the one the provider holds; the
decoded payload is then checked against the hash in the manifest. Without
verification (the baseline) the announced index is trusted; malformed and
repeated indices are still dropped because the decoder cannot use them.
"""

from __future__ import annotations

import hashlib
import http.client
import socket
import threading
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass

from . import codec, merkle

KINDS = ("ok", "refused", "timeout", "missing", "http_error", "error", "cancelled",
         "bad_proof", "wrong_holder", "malformed", "repeated")
STRATEGIES = ("lazy", "eager")


@dataclass(frozen=True)
class Manifest:
    obj: str
    size: int
    sha256: str
    k: int
    n: int
    chunk: int
    root: str        # Merkle root, hex
    holders: tuple   # provider that holds fragment j

    def as_dict(self) -> dict:
        d = asdict(self)
        d["holders"] = list(self.holders)
        return d


def make_object(obj: str, payload: bytes, k: int, n: int, holders):
    """Encode and commit. Returns (manifest, fragments, proofs, timings in ms)."""
    holders = tuple(int(h) for h in holders)
    if len(holders) != n or len(set(holders)) != n:
        raise ValueError("need n distinct holders")
    t0 = time.perf_counter()
    frags = codec.encode(payload, k, n)
    t1 = time.perf_counter()
    root, proofs = merkle.build(frags)
    t2 = time.perf_counter()
    man = Manifest(obj=obj, size=len(payload), sha256=hashlib.sha256(payload).hexdigest(),
                   k=k, n=n, chunk=len(frags[0]), root=root.hex(), holders=holders)
    return man, frags, proofs, {"encode_ms": 1e3 * (t1 - t0), "merkle_ms": 1e3 * (t2 - t1)}


class _Request:
    """Lets the retriever abort a request that is still open."""

    def __init__(self):
        self.lock = threading.Lock()
        self.conn = None
        self.cancelled = False

    def cancel(self) -> None:
        with self.lock:
            self.cancelled = True
            conn = self.conn
        sock = getattr(conn, "sock", None)
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass


class _Cancelled(Exception):
    pass


class Client:
    def __init__(self, endpoints: dict, timeout: float = 1.0, max_workers: int = 256):
        self.endpoints = dict(endpoints)
        self.timeout = float(timeout)
        self.pool = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="ecp")

    def close(self) -> None:
        self.pool.shutdown(wait=False, cancel_futures=True)

    # upload

    def _put(self, provider: int, kind: str, obj: str, index: int, n: int, proof, data: bytes) -> int:
        host, port = self.endpoints[provider]
        conn = http.client.HTTPConnection(host, port, timeout=max(10.0, self.timeout))
        try:
            conn.request("PUT", f"/{kind}/{obj}", body=data, headers={
                "X-Index": str(index), "X-N": str(n), "X-Proof": merkle.encode_proof(proof),
                "Content-Type": "application/octet-stream"})
            resp = conn.getresponse()
            resp.read()
        finally:
            conn.close()
        if resp.status != 200:
            raise RuntimeError(f"provider {provider} refused {kind}/{obj}: HTTP {resp.status}")
        return len(data)

    def upload(self, man: Manifest, frags, proofs, decoys: bool = False) -> dict:
        """Store fragment j at holders[j]. With decoys, holders[j] also keeps
        fragment j+1 (mod n), which it serves in "duplicate" mode."""
        jobs = [(man.holders[j], "frag", j) for j in range(man.n)]
        if decoys:
            jobs += [(man.holders[j], "decoy", (j + 1) % man.n) for j in range(man.n)]
        t0 = time.perf_counter()
        futs = [self.pool.submit(self._put, p, kind, man.obj, idx, man.n, proofs[idx], frags[idx])
                for p, kind, idx in jobs]
        total = sum(f.result() for f in futs)
        return {"upload_ms": 1e3 * (time.perf_counter() - t0), "upload_bytes": total}

    # retrieval

    def _get(self, req: _Request, provider: int, obj: str, expected: int, root: bytes,
             n: int, verify: bool) -> dict:
        out = {"kind": "error", "bytes": 0, "verify_ms": 0.0, "claimed": None, "data": None}
        host, port = self.endpoints[provider]
        conn = http.client.HTTPConnection(host, port, timeout=self.timeout)
        with req.lock:
            if req.cancelled:
                out["kind"] = "cancelled"
                return out
            req.conn = conn
        try:
            conn.connect()
            with req.lock:
                if req.cancelled:
                    raise _Cancelled
            conn.request("GET", f"/frag/{obj}")
            resp = conn.getresponse()
            if resp.status != 200:
                resp.read()
                out["kind"] = "missing" if resp.status == 404 else "http_error"
                return out
            claimed = int(resp.getheader("X-Index", "-1"))
            proof_hex = resp.getheader("X-Proof", "")
            parts = []
            while True:
                chunk = resp.read(1 << 16)
                if not chunk:
                    break
                parts.append(chunk)
                out["bytes"] += len(chunk)
            data = b"".join(parts)
            out.update(kind="ok", claimed=claimed, data=data)
            if verify:
                t0 = time.perf_counter()
                try:
                    good = merkle.verify(root, n, claimed, data, merkle.decode_proof(proof_hex))
                except ValueError:
                    good = False
                out["verify_ms"] = 1e3 * (time.perf_counter() - t0)
                if not good:
                    out["kind"] = "bad_proof"
                elif claimed != expected:
                    out["kind"] = "wrong_holder"
        except _Cancelled:
            out["kind"] = "cancelled"
        except ConnectionRefusedError:
            out["kind"] = "refused"
        except TimeoutError:   # socket.timeout is an alias of TimeoutError
            out["kind"] = "cancelled" if req.cancelled else "timeout"
        except (OSError, http.client.HTTPException, ValueError):
            out["kind"] = "cancelled" if req.cancelled else "error"
        finally:
            conn.close()
        return out

    def retrieve(self, man: Manifest, strategy: str = "lazy", verify: bool = True) -> dict:
        if strategy not in STRATEGIES:
            raise ValueError(f"unknown strategy {strategy!r}")
        n, k = man.n, man.k
        root = bytes.fromhex(man.root)
        counts = Counter({kind: 0 for kind in KINDS})
        accepted = {}
        handles = {}
        asked = 0
        received = 0
        verify_ms = 0.0
        t0 = time.perf_counter()

        def ask():
            nonlocal asked
            j = asked
            asked += 1
            req = _Request()
            fut = self.pool.submit(self._get, req, man.holders[j], man.obj, j, root, n, verify)
            handles[fut] = req
            return fut

        pending = {ask() for _ in range(k if strategy == "lazy" else n)}
        while pending and len(accepted) < k:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for fut in done:
                res = fut.result()
                received += res["bytes"]
                verify_ms += res["verify_ms"]
                kind = res["kind"]
                if kind == "ok":
                    idx, data = res["claimed"], res["data"]
                    if not 0 <= idx < n or len(data) != man.chunk:
                        kind = "malformed"
                    elif idx in accepted:
                        kind = "repeated"
                    else:
                        accepted[idx] = data
                counts[kind] += 1
                if kind != "ok" and asked < n and len(accepted) < k:
                    pending.add(ask())
        fetch_ms = 1e3 * (time.perf_counter() - t0)
        unused = len(pending)
        for fut in pending:
            handles[fut].cancel()

        t1 = time.perf_counter()
        data, outcome, used = None, "unrecoverable", []
        if len(accepted) >= k:
            used = sorted(accepted)[:k]
            try:
                data = codec.decode([accepted[i] for i in used], used, k, n, man.size)
            except ValueError:
                outcome = "decode_error"
        t2 = time.perf_counter()
        if data is not None:
            good = hashlib.sha256(data).hexdigest() == man.sha256
            if verify:
                outcome = "ok" if good else "hash_mismatch"
            else:   # the baseline cannot tell; the hash is checked only to score it
                outcome = "ok" if good else "silent_corruption"
        t3 = time.perf_counter()
        decode_ms = 1e3 * (t2 - t1)
        check_ms = 1e3 * (t3 - t2) if verify else 0.0

        if pending:   # bytes that cancelled requests had already received (outside the timed part)
            late, _ = wait(pending, timeout=self.timeout + 1.0)
            for fut in late:
                received += fut.result()["bytes"]

        result = {"outcome": outcome, "ok": outcome == "ok",
                  "latency_ms": fetch_ms + decode_ms + check_ms, "fetch_ms": fetch_ms,
                  "decode_ms": decode_ms, "check_ms": check_ms, "verify_ms": verify_ms,
                  "bytes": received, "requests": asked, "unused": unused, "used": used}
        result.update({f"n_{kind}": counts[kind] for kind in KINDS})
        return result
