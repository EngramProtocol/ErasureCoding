#!/usr/bin/env python3
"""Tables for a round-3 prototype run (scripts/run_proto.py).

Usage: python scripts/summarize_proto.py <run directory>
Writes summary.md into the run directory and prints it.
"""

from __future__ import annotations

import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def load(path: Path) -> list:
    if not path.exists():
        return []
    with gzip.open(path, "rt") as fh:
        return [json.loads(line) for line in fh]


def pct(x) -> str:
    return "-" if x is None else f"{100 * x:.1f}%"


def table(header, rows) -> list:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return out + [""]


def ordered(values) -> list:
    return list(dict.fromkeys(values))


def codec_section(run: Path) -> list:
    f = run / "codec.json"
    if not f.exists():
        return []
    c = json.loads(f.read_text())
    return ["## Codec", "",
            f"Payload {c['size']} bytes, RS({c['n']},{c['k']}): {c['decoded_ok']} of {c['subsets']} "
            f"{c['k']}-subsets decode to the payload. Encoding {c['encode_ms']:.2f} ms, decoding "
            f"{c['decode_mean_ms']:.2f} ms on average.", ""]


def outage_section(objs: list, rets: list) -> list:
    R = [r for r in rets if r["exp"] == "outage"]
    if not R:
        return []
    O = [o for o in objs if o["exp"] == "outage"]
    agree = sum(r["ok"] == r["predicted_ok"] for r in R)
    wrong = sum(r["outcome"] == "hash_mismatch" for r in R)
    lines = ["## Outage: observed against predicted", "",
             f"{len(R)} retrievals with one or two crashed domains. The outcome equals the prediction "
             f"from the true domains (decodable iff at most n - k fragments are lost) in {agree} of "
             f"{len(R)}. Wrong payloads accepted: {wrong}.", ""]
    compared = [o for o in O if o.get("sim_sel_match") is not None]
    if compared:
        lines += [f"Placements identical to the round-2 records: "
                  f"{sum(o['sim_sel_match'] for o in compared)} of {len(compared)}.", ""]
    by_obj = defaultdict(lambda: defaultdict(list))
    for r in R:
        by_obj[r["obj"]][len(r["down"])].append(r)
    rows = []
    for cond in ordered(o["cond"] for o in O):
        for policy in ordered(o["policy"] for o in O if o["cond"] == cond):
            group = [o for o in O if o["cond"] == cond and o["policy"] == policy]
            row = [cond, policy, len(group), pct(np.mean([o["claimed"] for o in group]))]
            for t, sim_key in ((1, "any_fail1"), (2, "any_fail2")):
                scen = [by_obj[o["obj"]][t] for o in group]
                if not all(scen):
                    row += ["-", "-", "-"]
                    continue
                observed = np.mean([any(not r["ok"] for r in s) for s in scen])
                model = np.mean([any(not r["predicted_ok"] for r in s) for s in scen])
                row += [pct(observed), pct(model), pct(np.mean([o[sim_key] for o in group]))]
            rows.append(row)
    lines += ["Share of objects lost in at least one scenario: observed in the prototype, predicted "
              "from the true domains, and `any_fail` of the simulation.", ""]
    lines += table(["condition", "policy", "objects", "claimed", "1 domain: observed", "predicted",
                    "simulation", "2 domains: observed", "predicted", "simulation"], rows)
    return lines


def faults_section(rets: list) -> list:
    F = [r for r in rets if r["exp"] == "faults"]
    if not F:
        return []
    lines = ["## Faulty holders on top of one crashed domain", ""]
    keys = ordered((r["policy"], r["mode"], r["f"]) for r in F)
    rows_v, rows_n = [], []
    for policy, mode, f in keys:
        V = [r for r in F if (r["policy"], r["mode"], r["f"]) == (policy, mode, f) and r["verify"]]
        N = [r for r in F if (r["policy"], r["mode"], r["f"]) == (policy, mode, f) and not r["verify"]]
        if V:
            rows_v.append([policy, mode, f, len(V), pct(np.mean([r["ok"] for r in V])),
                           pct(np.mean([r["predicted_ok"] for r in V])),
                           f"{sum(r['ok'] == r['predicted_ok'] for r in V)}/{len(V)}",
                           f"{np.mean([r['n_bad_proof'] for r in V]):.2f}",
                           f"{np.mean([r['n_wrong_holder'] for r in V]):.2f}",
                           sum(r["outcome"] == "hash_mismatch" for r in V)])
        if N:
            rows_n.append([policy, mode, f, len(N), pct(np.mean([r["outcome"] == "ok" for r in N])),
                           pct(np.mean([r["outcome"] == "silent_corruption" for r in N])),
                           pct(np.mean([r["outcome"] == "unrecoverable" for r in N])),
                           pct(np.mean([r["outcome"] == "decode_error" for r in N]))])
    if rows_v:
        lines += ["With verification (prediction: decodable iff lost + faulty <= n - k):", ""]
        lines += table(["policy", "mode", "faulty", "retrievals", "decoded", "predicted", "agree",
                        "bad proofs per retrieval", "wrong holder per retrieval", "wrong payloads"], rows_v)
    if rows_n:
        lines += ["Without verification (the announced index is trusted):", ""]
        lines += table(["policy", "mode", "faulty", "retrievals", "correct payload",
                        "silent corruption", "unrecoverable", "decode error"], rows_n)
    return lines


def perf_section(objs: list, rets: list) -> list:
    P = [r for r in rets if r["exp"] == "perf"]
    if not P:
        return []
    O = [o for o in objs if o["exp"] == "perf"]
    lines = ["## Cost of the storage path", ""]
    rows = []
    for size in ordered(o["size"] for o in O):
        g = [o for o in O if o["size"] == size]
        rows.append([size, len(g), f"{np.median([o['encode_ms'] for o in g]):.2f}",
                     f"{np.median([o['merkle_ms'] for o in g]):.2f}",
                     f"{np.median([o['upload_ms'] for o in g]):.1f}"])
    lines += table(["payload bytes", "objects", "encode ms (median)", "Merkle ms (median)",
                    "upload ms (median)"], rows)
    rows = []
    for size in ordered(r["size"] for r in P):
        for outage in ordered(r["outage"] for r in P):
            for strategy in ordered(r["strategy"] for r in P):
                g = [r for r in P if (r["size"], r["outage"], r["strategy"]) == (size, outage, strategy)]
                if not g:
                    continue
                lat = np.array([r["latency_ms"] for r in g])
                rows.append([size, outage, strategy, len(g), pct(np.mean([r["ok"] for r in g])),
                             f"{np.percentile(lat, 50):.1f}", f"{np.percentile(lat, 95):.1f}",
                             f"{np.mean([r['bytes'] / r['size'] for r in g]):.2f}",
                             f"{np.median([r['verify_ms'] for r in g]):.2f}",
                             f"{np.median([r['decode_ms'] for r in g]):.2f}"])
    lines += ["Retrieval with verification. Latency counts fetching, decoding and the payload hash; "
              "bytes are fragment bytes received per payload byte.", ""]
    lines += table(["payload bytes", "outage", "strategy", "retrievals", "decoded", "p50 ms",
                    "p95 ms", "bytes / payload", "verify ms (median)", "decode ms (median)"], rows)
    return lines


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    run = Path(sys.argv[1])
    meta = json.loads((run / "run_meta.json").read_text())
    objs = load(run / "objects.jsonl.gz")
    rets = load(run / "retrievals.jsonl.gz")
    d = meta["config"]["defaults"]
    lines = ["# Prototype run (E5)", "",
             f"Commit {meta['git_commit']}, seed base {meta['seed_base']}, {d['m']} providers, "
             f"{d['G']} domains, RS({d['n']},{d['k']}), zfec {meta['zfec']}, "
             f"elapsed {meta['elapsed_s']} s.", ""]
    lines += codec_section(run)
    lines += outage_section(objs, rets)
    lines += faults_section(rets)
    lines += perf_section(objs, rets)
    if (run / "provider_logs").exists():
        lines += ["Some providers wrote to stderr; see provider_logs/.", ""]
    text = "\n".join(lines)
    (run / "summary.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
