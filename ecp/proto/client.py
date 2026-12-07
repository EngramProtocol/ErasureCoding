"""Upload and retrieval of one erasure-coded object.

make_object() encodes a payload into n fragments and commits to them with a
Merkle root. Fragment j goes to provider holders[j] together with its proof.
The manifest keeps the root, the payload hash, the holder of each index and
the codec; its digest binds the root to the object and the codec version, and
the client must obtain the manifest from a trusted source.

retrieve() asks holders for their fragments under one read schedule:
  lazy   ask the holders of fragments 0..k-1 first (the data fragments, so no
         parity decoding is needed when all of them answer) and ask the next
         holder each time a request fails, a fragment is rejected, or (hash-only
         client) the fragments at hand do not decode to the payload hash
  eager  ask all n holders at once and cancel what is still open once the
         payload is recovered

and one of three checks:
  merkle  a fragment is accepted only if its proof checks against the root at
          the announced index and that index is the one the provider holds
          (foreign="accept" instead takes a valid fragment of another index for
          that index); the decoded payload is then checked against the hash
  hash    no proof; the decoded payload is checked against the hash and, on a
          mismatch, the client decodes other k-subsets as more fragments arrive
  none    baseline without any check: the first decode is returned (the hash
          is compared only to score the run)
Without proofs a fragment is placed at the index the manifest gives its holder
(index="manifest") or at the index the provider announces ("announced", the
client without checks of round 3). Repeated and out-of-range indices are
always dropped, because the decoder cannot use them.

Byte counts: "bytes" is fragment body bytes read by the client (including what
cancelled requests had received), "wire_in" and "wire_out" are all bytes read
from and written to the sockets (status lines, headers with proofs, bodies).
"""

from __future__ import annotations

import hashlib
import http.client
import itertools
import json
import socket
import threading
import time
from collections import Counter
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict, dataclass

import zfec

from . import codec, merkle

KINDS = ("ok", "foreign", "refused", "timeout", "missing", "http_error", "error", "cancelled",
         "bad_proof", "wrong_holder", "malformed", "repeated")
STRATEGIES = ("lazy", "eager")
CHECKS = ("merkle", "hash", "none")
INDEX_SOURCES = ("manifest", "announced")
CODEC_ID = f"zfec-{getattr(zfec, '__version__', 'unknown')}/systematic"
MERKLE_ID = "sha256-index-leaf-v1"


@dataclass(frozen=True)
class Manifest:
    obj: str
    size: int
    sha256: str
    k: int
    n: int
    chunk: int
    root: str               # Merkle root, hex
    holders: tuple          # provider that holds fragment j
    codec: str = CODEC_ID
    commitment: str = MERKLE_ID

    def as_dict(self) -> dict:
        d = asdict(self)
        d["holders"] = list(self.holders)
        return d

    def digest(self) -> str:
        """Hash that binds the root to the object, its size and hash, and the codec."""
        fields = {key: getattr(self, key) for key in
                  ("obj", "size", "sha256", "k", "n", "chunk", "root", "codec", "commitment")}
        return hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()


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


class _CountingReader:
    def __init__(self, raw, counter: list):
        self._raw, self._counter = raw, counter

    def read(self, *args):
        data = self._raw.read(*args)
        self._counter[0] += len(data or b"")
        return data

    def read1(self, *args):
        data = self._raw.read1(*args)
        self._counter[0] += len(data or b"")
        return data

    def readinto(self, buf):
        got = self._raw.readinto(buf)
        self._counter[0] += got or 0
        return got

    def readline(self, *args):
        data = self._raw.readline(*args)
        self._counter[0] += len(data or b"")
        return data

    def __getattr__(self, name):
        return getattr(self._raw, name)


class _CountingSocket:
    """Socket proxy that counts the bytes http.client reads and writes."""

    def __init__(self, sock, counter_in: list, counter_out: list):
        self._sock, self._in, self._out = sock, counter_in, counter_out

    def makefile(self, *args, **kwargs):
        return _CountingReader(self._sock.makefile(*args, **kwargs), self._in)

    def sendall(self, data, *args):
        self._sock.sendall(data, *args)
        self._out[0] += len(data)

    def __getattr__(self, name):
        return getattr(self._sock, name)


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

    def upload(self, man: Manifest, frags, proofs, decoys: bool = False, only=None) -> dict:
        """Store fragment j at holders[j]. With decoys, holders[j] also keeps
        fragment j+1 (mod n), which it serves in "duplicate" mode. `only`
        restricts the upload to the given providers (to restore wiped ones)."""
        jobs = [(man.holders[j], "frag", j) for j in range(man.n)]
        if decoys:
            jobs += [(man.holders[j], "decoy", (j + 1) % man.n) for j in range(man.n)]
        if only is not None:
            keep = set(only)
            jobs = [job for job in jobs if job[0] in keep]
        t0 = time.perf_counter()
        futs = [self.pool.submit(self._put, p, kind, man.obj, idx, man.n, proofs[idx], frags[idx])
                for p, kind, idx in jobs]
        total = sum(f.result() for f in futs)
        return {"upload_ms": 1e3 * (time.perf_counter() - t0), "upload_bytes": total}

    # retrieval

    def _get(self, req: _Request, provider: int, obj: str, expected: int, root: bytes,
             n: int, check: str, foreign: str) -> dict:
        wire_in, wire_out = [0], [0]
        out = {"kind": "error", "bytes": 0, "verify_ms": 0.0, "claimed": None, "data": None,
               "expected": expected}
        host, port = self.endpoints[provider]
        conn = http.client.HTTPConnection(host, port, timeout=self.timeout)
        with req.lock:
            if req.cancelled:
                out.update(kind="cancelled", wire_in=0, wire_out=0)
                return out
            req.conn = conn
        try:
            conn.connect()
            conn.sock = _CountingSocket(conn.sock, wire_in, wire_out)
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
            if check == "merkle":
                t0 = time.perf_counter()
                try:
                    good = merkle.verify(root, n, claimed, data, merkle.decode_proof(proof_hex))
                except ValueError:
                    good = False
                out["verify_ms"] = 1e3 * (time.perf_counter() - t0)
                if not good:
                    out["kind"] = "bad_proof"
                elif claimed != expected:
                    out["kind"] = "foreign" if foreign == "accept" else "wrong_holder"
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
            out["wire_in"], out["wire_out"] = wire_in[0], wire_out[0]
        return out

    def retrieve(self, man: Manifest, strategy: str = "lazy", check: str = "merkle",
                 foreign: str = "reject", verify=None, index: str = "manifest") -> dict:
        """Recover the payload. `verify` is the round-3 interface: True is
        check="merkle", False is check="none" with the announced index. `index`
        matters only without proofs; the merkle check always uses the announced
        index and compares it with the manifest."""
        if verify is not None:
            check, index = ("merkle", "announced") if verify else ("none", "announced")
        if (strategy not in STRATEGIES or check not in CHECKS or foreign not in ("reject", "accept")
                or index not in INDEX_SOURCES):
            raise ValueError(f"unknown strategy, check, foreign or index policy: "
                             f"{strategy}, {check}, {foreign}, {index}")
        announced = check == "merkle" or index == "announced"
        n, k = man.n, man.k
        root = bytes.fromhex(man.root)
        counts = Counter({kind: 0 for kind in KINDS})
        accepted = {}
        handles = {}
        asked = 0
        received = wire_in = wire_out = 0
        verify_ms = decode_s = 0.0
        decodes = wrong_decodes = 0
        result_data = None
        t0 = time.perf_counter()

        def ask():
            nonlocal asked
            j = asked
            asked += 1
            req = _Request()
            fut = self.pool.submit(self._get, req, man.holders[j], man.obj, j, root, n, check, foreign)
            handles[fut] = req
            return fut

        def try_subsets(newest: int):
            """Hash-only client: decode every k-subset that contains the newest fragment."""
            nonlocal decodes, wrong_decodes, decode_s
            others = sorted(i for i in accepted if i != newest)
            for comb in itertools.combinations(others, k - 1):
                subset = sorted(comb + (newest,))
                t = time.perf_counter()
                try:
                    data = codec.decode([accepted[i] for i in subset], subset, k, n, man.size)
                except ValueError:
                    data = None
                good = data is not None and hashlib.sha256(data).hexdigest() == man.sha256
                decode_s += time.perf_counter() - t
                decodes += 1
                if good:
                    return data, subset
                wrong_decodes += 1
            return None

        used = []
        pending = {ask() for _ in range(k if strategy == "lazy" else n)}
        while pending:
            done, pending = wait(pending, return_when=FIRST_COMPLETED)
            for fut in done:
                res = fut.result()
                received += res["bytes"]
                wire_in += res["wire_in"]
                wire_out += res["wire_out"]
                verify_ms += res["verify_ms"]
                kind = res["kind"]
                if kind in ("ok", "foreign"):
                    idx = res["claimed"] if announced else res["expected"]
                    data = res["data"]
                    if not 0 <= idx < n or len(data) != man.chunk:
                        kind = "malformed"
                    elif idx in accepted:
                        kind = "repeated"
                    else:
                        accepted[idx] = data
                        if check == "hash" and result_data is None and len(accepted) >= k:
                            found = try_subsets(idx)
                            if found is not None:
                                result_data, used = found
                counts[kind] += 1
                if kind not in ("ok", "foreign") and asked < n:
                    pending.add(ask())
            if check == "hash":
                if result_data is not None:
                    break
                if not pending and asked < n:      # decoded to the wrong hash: ask one more holder
                    pending.add(ask())
            elif len(accepted) >= k:
                break
        fetch_end = time.perf_counter()
        unused = len(pending)
        for fut in pending:
            handles[fut].cancel()

        outcome = "unrecoverable"
        if check == "hash":
            fetch_ms = 1e3 * (fetch_end - t0) - 1e3 * decode_s
            if result_data is not None:
                outcome = "ok"
            elif len(accepted) >= k:
                outcome = "rejected"
            decode_ms, check_ms = 1e3 * decode_s, 0.0
            latency_ms = 1e3 * (fetch_end - t0)
        else:
            fetch_ms = 1e3 * (fetch_end - t0)
            t1 = time.perf_counter()
            data = None
            if len(accepted) >= k:
                used = sorted(accepted)[:k]
                try:
                    data = codec.decode([accepted[i] for i in used], used, k, n, man.size)
                    decodes = 1
                except ValueError:
                    outcome = "decode_error"
            t2 = time.perf_counter()
            if data is not None:
                good = hashlib.sha256(data).hexdigest() == man.sha256
                wrong_decodes = 0 if good else 1
                if check == "merkle":
                    outcome = "ok" if good else "hash_mismatch"
                else:   # the baseline cannot tell; the hash is compared only to score it
                    outcome = "ok" if good else "silent_corruption"
            t3 = time.perf_counter()
            decode_ms = 1e3 * (t2 - t1)
            check_ms = 1e3 * (t3 - t2) if check == "merkle" else 0.0
            latency_ms = fetch_ms + decode_ms + check_ms

        if pending:   # what cancelled requests had received before stopping (outside the timed part)
            late, _ = wait(pending, timeout=self.timeout + 1.0)
            for fut in late:
                res = fut.result()
                received += res["bytes"]
                wire_in += res["wire_in"]
                wire_out += res["wire_out"]

        detected = (counts["bad_proof"] + counts["wrong_holder"] > 0) or (check != "none" and wrong_decodes > 0)
        result = {"outcome": outcome, "ok": outcome == "ok", "check": check, "foreign": foreign,
                  "index": "announced" if announced else "manifest",
                  "latency_ms": latency_ms, "fetch_ms": fetch_ms, "decode_ms": decode_ms,
                  "check_ms": check_ms, "verify_ms": verify_ms, "decodes": decodes,
                  "wrong_decodes": wrong_decodes, "detected": bool(detected),
                  "accepted_wrong": outcome == "silent_corruption",
                  "bytes": received, "wire_in": wire_in, "wire_out": wire_out,
                  "requests": asked, "unused": unused, "used": list(used)}
        result.update({f"n_{kind}": counts[kind] for kind in KINDS})
        return result
