"""Tests for the storage prototype (rounds 3 and 5).

The integration tests start 16 provider processes on 127.0.0.1; the runner
tests start their own small fleets through scripts/run_proto.py.
"""

import dataclasses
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
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ecp.proto import codec, merkle  # noqa: E402
from ecp.proto.client import CODEC_ID, Client, make_object  # noqa: E402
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


class TestManifest(unittest.TestCase):
    def test_digest_binds_root_object_and_codec(self):
        payload = os.urandom(1000)
        man, _, _, _ = make_object("o", payload, 10, 16, range(16))
        again, _, _, _ = make_object("o", payload, 10, 16, range(16, 32))
        self.assertEqual(man.digest(), again.digest())          # holders are not part of it
        self.assertEqual(man.codec, CODEC_ID)
        for change in ({"root": "00" * 32}, {"codec": "zfec-0/systematic"}, {"obj": "p"},
                       {"size": 999}, {"commitment": "other"}):
            self.assertNotEqual(man.digest(), dataclasses.replace(man, **change).digest(), change)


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
        cls.man, cls.frags, cls.proofs, _ = make_object("obj-1", cls.payload, cls.k, cls.n, range(cls.n))
        cls.client.upload(cls.man, cls.frags, cls.proofs, decoys=True)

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
        for i in list(self.fleet.net):
            self.fleet.set_net(i)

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

    def test_hash_only_client_finds_a_clean_subset_or_gives_up(self):
        self.fleet.set_modes(0, {self.man.obj: "corrupt"})
        res = self.client.retrieve(self.man, check="hash")
        # fragments 0..9 decode wrongly; with fragment 10 the tenth subset tried leaves 0 out
        self.assertEqual((res["outcome"], res["decodes"], res["wrong_decodes"]), ("ok", 11, 10))
        self.assertTrue(res["detected"])
        self.assertNotIn(0, res["used"])
        for p in range(1, 5):
            self.fleet.set_modes(p, {self.man.obj: "corrupt"})
        self.fleet.crash([14, 15])                    # 9 good fragments left
        hashed = self.client.retrieve(self.man, check="hash")
        self.assertEqual((hashed["outcome"], hashed["decodes"]), ("rejected", 1001))   # C(14, 10)
        self.assertEqual(self.client.retrieve(self.man, check="none")["outcome"], "silent_corruption")
        strict = self.client.retrieve(self.man)
        self.assertEqual((strict["outcome"], strict["n_bad_proof"]), ("unrecoverable", 5))

    def test_index_source_decides_which_fault_misleads_a_client_without_checks(self):
        self.fleet.set_modes(0, {self.man.obj: "wrong_index"})   # fragment 0 announced as 1
        none = self.client.retrieve(self.man, check="none")       # takes the index of the manifest
        hashed = self.client.retrieve(self.man, check="hash")
        strict = self.client.retrieve(self.man)                   # proof fails at the announced index
        self.assertEqual((none["outcome"], hashed["outcome"], hashed["decodes"]), ("ok", "ok", 1))
        self.assertEqual((strict["outcome"], strict["n_bad_proof"], strict["requests"]), ("ok", 1, self.k + 1))
        self.fleet.set_modes(0, {self.man.obj: "duplicate"})     # fragment 1, announced as 1
        by_manifest = self.client.retrieve(self.man, check="none")
        by_label = self.client.retrieve(self.man, check="none", index="announced")
        self.assertEqual((by_manifest["outcome"], by_label["outcome"]), ("silent_corruption", "ok"))
        self.assertEqual(self.client.retrieve(self.man, verify=False)["index"], "announced")   # round 3

    def test_foreign_fragments_fill_in_for_crashed_holders(self):
        self.fleet.crash(range(6))
        self.fleet.set_modes(15, {self.man.obj: "duplicate"})    # serves its decoy, fragment 0
        strict = self.client.retrieve(self.man)
        flex = self.client.retrieve(self.man, foreign="accept")
        self.assertEqual((strict["outcome"], strict["n_wrong_holder"]), ("unrecoverable", 1))
        self.assertEqual((flex["outcome"], flex["n_foreign"]), ("ok", 1))
        self.assertIn(0, flex["used"])

    def test_byte_counters_agree_on_both_sides(self):
        time.sleep(0.3)                                # let earlier cancelled responses finish
        self.fleet.reset_stats()
        res = self.client.retrieve(self.man, "lazy")
        stats = self.fleet.stats()
        self.assertEqual(stats["get_requests"], self.k)
        self.assertEqual(stats["bytes_out"], res["wire_in"])
        self.assertEqual(stats["write_errors"], 0)
        self.assertGreater(res["wire_in"], res["bytes"])          # status lines, headers and proofs

    def test_emulated_delay_survives_a_restart(self):
        self.fleet.set_net(3, delay_ms=300)
        lazy = self.client.retrieve(self.man, "lazy")              # holder 3 is among the first k
        eager = self.client.retrieve(self.man, "eager")            # 15 others answer at once
        self.assertEqual((lazy["outcome"], eager["outcome"]), ("ok", "ok"))
        self.assertGreaterEqual(lazy["fetch_ms"], 290)
        self.assertLess(eager["fetch_ms"], 250)
        self.fleet.crash([3])
        self.fleet.restart([3])
        self.assertGreaterEqual(self.client.retrieve(self.man, "lazy")["fetch_ms"], 290)

    def test_wiped_fragments_stay_lost_until_uploaded_again(self):
        try:
            self.fleet.wipe(range(7))
            self.assertEqual(self.client.retrieve(self.man)["outcome"], "unrecoverable")
            self.fleet.crash(range(7))
            self.fleet.restart(range(7))
            res = self.client.retrieve(self.man)
            self.assertEqual((res["outcome"], res["n_missing"]), ("unrecoverable", 7))
        finally:
            self.client.upload(self.man, self.frags, self.proofs, decoys=True, only=range(7))
        self.assertEqual(self.client.retrieve(self.man)["outcome"], "ok")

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

    def test_round5_parts(self):
        tmp = Path(tempfile.mkdtemp(prefix="ecp_run5_"))
        try:
            cfg = {
                "seed_set": "dev", "networks": 1, "sessions": 2, "base_port": 0, "timeout_s": 0.3,
                "defaults": {"m": 16, "G": 4, "n": 8, "k": 5, "budget_pct": 100, "amb": 0.0,
                             "full_unknown": 0.0, "wrong": 0.0, "wrong_mode": "random",
                             "time_limit": 5.0},
                "conditions": [{"name": "S_skw", "dist": "skewed", "amb": 0.5,
                                "policies": ["B1.t1s0", "B3.t1s0", "B3.t1s1"]}],
                "integrity": {"condition": "S_skw", "policies": ["B3.t1s0", "B3.t1s1"], "size": 4096,
                              "modes": ["corrupt", "wrong_index", "duplicate"], "f": [1],
                              "clients": [{"name": "none", "check": "none"},
                                          {"name": "none_label", "check": "none", "index": "announced"},
                                          {"name": "hash", "check": "hash"},
                                          {"name": "merkle", "check": "merkle"},
                                          {"name": "merkle_flex", "check": "merkle", "foreign": "accept"}]},
                "latency": {"condition": "S_skw", "policies": ["B3.t1s1"], "net": 0, "objects": 1,
                            "size": 8192, "rtt_ms_by_domain": [5, 10, 15, 20], "jitter_ms": 1,
                            "rate_mbps": 100, "timeout_s": 0.5, "outages": ["none", "crash", "hang"],
                            "domain": 0, "strategies": ["lazy", "eager"], "reps": 1, "warmup": 0,
                            "settle_s": 0.1},
                "persistence": {"condition": "S_skw", "policies": ["B3.t1s0"], "net": 0, "sessions": 2,
                                "size": 4096, "domains": [0, 1]},
            }
            (tmp / "cfg.json").write_text(json.dumps(cfg))
            out = tmp / "run"
            proc = subprocess.run([sys.executable, str(ROOT / "scripts" / "run_proto.py"),
                                   "--config", str(tmp / "cfg.json"), "--out", str(out),
                                   "--base-port", str(free_base_port(16))],
                                  capture_output=True, text=True, timeout=600)
            self.assertEqual(proc.returncode, 0, proc.stderr[-3000:])
            with gzip.open(out / "retrievals.jsonl.gz", "rt") as fh:
                rets = [json.loads(line) for line in fh]
            self.assertEqual({r["exp"] for r in rets}, {"integrity", "latency", "persistence"})
            integrity = [r for r in rets if r["exp"] == "integrity"]
            self.assertEqual({r["client"] for r in integrity},
                             {"none", "none_label", "hash", "merkle", "merkle_flex"})
            strict = [r for r in integrity if r["client"] == "merkle"]
            self.assertTrue(strict and all(r["ok"] == r["predicted_ok"] for r in strict))
            for r in integrity:
                if r["check"] != "none":
                    self.assertIsNotNone(r["guaranteed_ok"])
                    self.assertTrue(r["ok"] or not r["guaranteed_ok"], r)
                    self.assertNotIn(r["outcome"], ("silent_corruption", "hash_mismatch"))
            persistence = [r for r in rets if r["exp"] == "persistence"]
            self.assertEqual({r["phase"] for r in persistence},
                             {"crash", "after_restart", "wipe", "after_wipe_restart"})
            self.assertTrue(all(r["ok"] == r["predicted_ok"] for r in persistence))
            self.assertTrue(all(r["ok"] for r in persistence if r["phase"] == "after_restart"))
            groups = [json.loads(line) for line in (out / "groups.jsonl").read_text().splitlines()]
            self.assertEqual(len(groups), 6)
            for g in groups:
                self.assertGreaterEqual(g["server_bytes_out"], g["client_wire_in"])
                if g["strategy"] == "lazy":
                    self.assertEqual(g["server_bytes_out"], g["client_wire_in"])
            meta = json.loads((out / "run_meta.json").read_text())
            self.assertIn("logical_cpus", meta["machine"])
            subprocess.run([sys.executable, str(ROOT / "scripts" / "summarize_proto.py"), str(out)],
                           check=True, capture_output=True, timeout=120)
            summary = (out / "summary.md").read_text()
            for heading in ("Integrity", "Latency", "Bytes on both sides", "Temporary unavailability"):
                self.assertIn(heading, summary)
            self.assertIn("tab:integrity", (out / "tables_proto.tex").read_text())
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
