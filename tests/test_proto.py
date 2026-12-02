"""Tests for the storage prototype (round 3).

The integration tests start 16 provider processes on 127.0.0.1; the runner
test starts its own small fleet through scripts/run_proto.py.
"""

import gzip
import hashlib
import itertools
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ecp.proto import codec, merkle  # noqa: E402
from ecp.proto.client import Client, make_object  # noqa: E402
from ecp.proto.fleet import Fleet, busy_ports  # noqa: E402


def free_base_port(count: int) -> int:
    rnd = random.Random(os.getpid())
    for _ in range(200):
        base = rnd.randrange(20000, 30000 - count)
        if not busy_ports(base, count):
            return base
    raise RuntimeError("no free port range found")


class TestMerkle(unittest.TestCase):
    def test_every_fragment_verifies(self):
        for n in (1, 2, 3, 5, 8, 16, 17):
            frags = [os.urandom(37 + i) for i in range(n)]
            root, proofs = merkle.build(frags)
            for i in range(n):
                self.assertTrue(merkle.verify(root, n, i, frags[i], proofs[i]))
                self.assertEqual(merkle.decode_proof(merkle.encode_proof(proofs[i])), proofs[i])

    def test_rejects_tampering(self):
        n = 16
        frags = [os.urandom(64) for _ in range(n)]
        root, proofs = merkle.build(frags)
        bad = bytearray(frags[3])
        bad[0] ^= 1
        self.assertFalse(merkle.verify(root, n, 3, bytes(bad), proofs[3]))      # changed data
        self.assertFalse(merkle.verify(root, n, 4, frags[3], proofs[3]))        # other index
        self.assertFalse(merkle.verify(root, n, 4, frags[3], proofs[4]))        # other index and proof
        self.assertFalse(merkle.verify(root, n, 3, frags[3], proofs[3][:-1]))   # short proof
        self.assertFalse(merkle.verify(root, n, 16, frags[3], proofs[3]))       # index out of range
        other_root, _ = merkle.build([os.urandom(64) for _ in range(n)])
        self.assertFalse(merkle.verify(other_root, n, 3, frags[3], proofs[3]))
        with self.assertRaises(ValueError):
            merkle.decode_proof("ab" * 31)


class TestCodec(unittest.TestCase):
    def test_every_k_subset_decodes_in_any_order(self):
        k, n = 10, 16
        payload = os.urandom(4003)
        frags = codec.encode(payload, k, n)
        self.assertEqual(len(frags), n)
        self.assertEqual(b"".join(frags[:k])[:len(payload)], payload)   # systematic
        rnd = random.Random(1)
        count = 0
        for sub in itertools.combinations(range(n), k):
            order = list(sub)
            rnd.shuffle(order)
            self.assertEqual(codec.decode([frags[i] for i in order], order, k, n, len(payload)), payload)
            count += 1
        self.assertEqual(count, 8008)

    def test_small_and_empty_payloads(self):
        for size in (0, 1, 9, 10, 11):
            payload = os.urandom(size)
            frags = codec.encode(payload, 10, 16)
            self.assertEqual(codec.decode(frags[6:], range(6, 16), 10, 16, size), payload)

    def test_rejects_repeated_or_out_of_range_numbers(self):
        frags = codec.encode(os.urandom(1000), 10, 16)
        with self.assertRaises(ValueError):
            codec.decode(frags[:10], [0, 0, 2, 3, 4, 5, 6, 7, 8, 9], 10, 16, 1000)
        with self.assertRaises(ValueError):
            codec.decode(frags[:10], [16, 1, 2, 3, 4, 5, 6, 7, 8, 9], 10, 16, 1000)
        with self.assertRaises(ValueError):
            codec.decode(frags[:9], range(9), 10, 16, 1000)


class TestProviders(unittest.TestCase):
    n, k = 16, 10

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="ecp_test_")
        cls.fleet = Fleet(cls.n, free_base_port(cls.n), Path(cls.tmp) / "data",
                          log_dir=Path(cls.tmp) / "logs")
        cls.fleet.start()
        cls.client = Client(cls.fleet.endpoints(), timeout=0.5)
        cls.payload = os.urandom(50_000)
        cls.man, frags, proofs, _ = make_object("obj-1", cls.payload, cls.k, cls.n, range(cls.n))
        cls.client.upload(cls.man, frags, proofs, decoys=True)

    @classmethod
    def tearDownClass(cls):
        cls.client.close()
        cls.fleet.close()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def tearDown(self):
        if self.fleet.paused:
            self.fleet.resume(sorted(self.fleet.paused))
        dead = [i for i, p in self.fleet.procs.items() if p.poll() is not None]
        if dead:
            self.fleet.restart(dead)
        for i in range(self.n):
            self.fleet.set_modes(i, {})

    def test_lazy_and_eager_round_trip(self):
        lazy = self.client.retrieve(self.man, "lazy")
        eager = self.client.retrieve(self.man, "eager")
        self.assertEqual((lazy["outcome"], eager["outcome"]), ("ok", "ok"))
        self.assertEqual(lazy["requests"], self.k)
        self.assertEqual(lazy["bytes"], self.k * self.man.chunk)
        self.assertEqual(lazy["used"], list(range(self.k)))
        self.assertGreaterEqual(eager["bytes"], self.k * self.man.chunk)

    def test_survives_n_minus_k_crashes_and_restart_keeps_fragments(self):
        self.fleet.crash(range(6))
        res = self.client.retrieve(self.man)
        self.assertEqual((res["outcome"], res["n_refused"]), ("ok", 6))
        self.fleet.crash([6])
        self.assertEqual(self.client.retrieve(self.man)["outcome"], "unrecoverable")
        self.fleet.restart(range(7))
        self.assertEqual(self.client.retrieve(self.man)["outcome"], "ok")

    def test_verification_rejects_each_fault_type(self):
        for p, mode in {10: "corrupt", 11: "corrupt", 12: "wrong_index", 13: "duplicate"}.items():
            self.fleet.set_modes(p, {self.man.obj: mode})
        self.fleet.crash([0, 1])
        res = self.client.retrieve(self.man)          # 2 crashed + 4 faulty = n - k
        self.assertEqual(res["outcome"], "ok")
        self.assertEqual((res["n_refused"], res["n_bad_proof"], res["n_wrong_holder"]), (2, 3, 1))
        self.fleet.set_modes(14, {self.man.obj: "missing"})
        self.assertEqual(self.client.retrieve(self.man)["outcome"], "unrecoverable")

    def test_without_verification_a_corrupt_fragment_goes_unnoticed(self):
        self.fleet.set_modes(0, {self.man.obj: "corrupt"})
        self.assertEqual(self.client.retrieve(self.man, verify=False)["outcome"], "silent_corruption")
        checked = self.client.retrieve(self.man)
        self.assertEqual((checked["outcome"], checked["n_bad_proof"]), ("ok", 1))

    def test_paused_holders_cost_a_timeout_only_for_lazy(self):
        self.fleet.pause([0, 1])
        eager = self.client.retrieve(self.man, "eager")
        lazy = self.client.retrieve(self.man, "lazy")
        self.assertEqual((eager["outcome"], lazy["outcome"]), ("ok", "ok"))
        self.assertEqual((eager["n_timeout"], lazy["n_timeout"]), (0, 2))
        self.assertGreaterEqual(lazy["fetch_ms"], 450)
        self.assertLess(eager["fetch_ms"], lazy["fetch_ms"])


class TestRunner(unittest.TestCase):
    def test_small_run_agrees_with_predictions(self):
        tmp = Path(tempfile.mkdtemp(prefix="ecp_run_"))
        try:
            cfg = {
                "seed_set": "dev", "networks": 1, "sessions": 2, "base_port": 0, "timeout_s": 0.3,
                "defaults": {"m": 16, "G": 4, "n": 8, "k": 5, "budget_pct": 100, "amb": 0.0,
                             "full_unknown": 0.0, "wrong": 0.0, "wrong_mode": "random",
                             "time_limit": 5.0},
                "codec": {"size": 2000},
                "outage": {"size": 4096, "t": [1, 2], "conditions": [
                    {"name": "S_skw", "dist": "skewed", "amb": 0.5,
                     "policies": ["B1.t1s0", "B3.t1s0", "B3.t1s1"]}]},
                "faults": {"condition": "S_skw", "policies": ["B3.t1s0"],
                           "modes": ["corrupt", "duplicate"], "f": [1], "verify": [True, False]},
                "perf": {"condition": "S_skw", "policy": "B3.t1s0", "net": 0, "objects": 2,
                         "domain": 0, "sizes": [8192], "outages": ["none", "crash", "hang"],
                         "strategies": ["lazy", "eager"], "reps": 1, "warmup": 1},
            }
            (tmp / "cfg.json").write_text(json.dumps(cfg))
            out = tmp / "run"
            proc = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_proto.py"),
                                   "--config", str(tmp / "cfg.json"), "--out", str(out),
                                   "--base-port", str(free_base_port(16))],
                                  capture_output=True, text=True, timeout=600)
            self.assertEqual(proc.returncode, 0, proc.stderr[-3000:])
            codec_res = json.loads((out / "codec.json").read_text())
            self.assertEqual(codec_res["decoded_ok"], codec_res["subsets"])
            with gzip.open(out / "retrievals.jsonl.gz", "rt") as fh:
                rets = [json.loads(line) for line in fh]
            self.assertEqual({r["exp"] for r in rets}, {"outage", "faults", "perf"})
            checked = [r for r in rets if r["predicted_ok"] is not None]
            self.assertTrue(checked)
            self.assertTrue(all(r["ok"] == r["predicted_ok"] for r in checked))
            self.assertFalse(any(r["outcome"] == "hash_mismatch" for r in rets))
            for line in (out / "manifest.sha256").read_text().splitlines():
                digest, name = line.split("  ")
                self.assertEqual(hashlib.sha256((out / name).read_bytes()).hexdigest(), digest)
            subprocess.run([sys.executable, str(ROOT / "scripts" / "summarize_proto.py"), str(out)],
                           check=True, capture_output=True, timeout=120)
            self.assertIn("Outage", (out / "summary.md").read_text())
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
