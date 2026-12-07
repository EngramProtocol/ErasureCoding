#!/usr/bin/env python3
"""Tables for a prototype run (scripts/run_proto.py, rounds 3 and 5).

Usage: python scripts/summarize_proto.py <run directory>
Writes summary.md (and tables_proto.tex when the run has an integrity or
latency experiment) into the run directory and prints the summary.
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


def ratio(num, den) -> str:
    return "-" if not den else f"{num / den:.3f}"


def frac(num, den) -> str:
    return f"{num}/{den}"


def tex_escape(text) -> str:
    return str(text).replace("%", r"\%").replace("_", r"\_")


def human_size(size: int) -> str:
    for unit, shift in (("MiB", 20), ("KiB", 10)):
        if size >= 1 << shift and size % (1 << shift) == 0:
            return f"{size >> shift} {unit}"
    return f"{size} bytes"


def tex_policy(policy: str) -> str:
    """'B3.t1s2' -> 'B3 (1,2)': rule, protected domains r, spare fragments s."""
    rule, _, rest = policy.partition(".t")
    r, _, s_ = rest.partition("s")
    return f"{rule} ({r},{s_})" if r.isdigit() and s_.isdigit() else tex_escape(policy)


CLIENT_TEXT = {"none": "no check", "none_label": "no check, announced index", "hash": "payload hash only",
               "merkle": "proof + holder check", "merkle_flex": "proof, foreign accepted"}
CLIENT_TEX = {"none": "None", "none_label": "None, label", "hash": "Hash", "merkle": "Merkle",
              "merkle_flex": "Merkle, flex"}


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
        lines += ["Without any check (no proof, no payload hash):", ""]
        lines += table(["policy", "mode", "faulty", "retrievals", "correct payload",
                        "silent corruption", "unrecoverable", "decode error"], rows_n)
    return lines


def integrity_section(rets: list, p: int):
    I = [r for r in rets if r["exp"] == "integrity"]
    if not I:
        return [], []
    clients = ordered(r["client"] for r in I)
    strict = [r for r in I if r["predicted_ok"] is not None]
    lines = ["## Integrity: clients against faulty holders", "",
             f"{len(I)} retrievals. Each scenario crashes one domain and makes f live holders of every "
             "object faulty (corrupt bytes, a wrong announced index, or a valid fragment of another index); "
             f"every client retrieves every object in every scenario. Within the guarantee means "
             f"lost + f <= n - k = {p}. Clients: " +
             "; ".join(f"`{c}` {CLIENT_TEXT.get(c, c)}" for c in clients) + ".", ""]
    if strict:
        lines += [f"The proof-checking client decodes exactly when lost + f <= n - k in "
                  f"{sum(r['ok'] == r['predicted_ok'] for r in strict)} of {len(strict)} retrievals.", ""]
    rows, tex_rows = [], []
    for c in clients:
        g = [r for r in I if r["client"] == c]
        inside = [r for r in g if r["lost"] + r["f"] <= p]
        outside = [r for r in g if r["lost"] + r["f"] > p]
        wrong = sum(r["outcome"] in ("silent_corruption", "hash_mismatch") for r in g)
        dec = np.array([r["decodes"] for r in g])
        lat = np.array([r["latency_ms"] for r in g])
        wire = np.mean([r["wire_in"] / r["size"] for r in g])
        rows.append([c, len(g), pct(np.mean([r["ok"] for r in g])),
                     frac(sum(r["ok"] for r in inside), len(inside)),
                     frac(sum(r["ok"] for r in outside), len(outside)),
                     pct(np.mean([r["wrong_decodes"] > 0 for r in g])), wrong,
                     pct(np.mean([r["detected"] for r in g])), f"{dec.mean():.2f}", int(dec.max()),
                     f"{wire:.2f}", f"{np.percentile(lat, 50):.1f}", f"{np.percentile(lat, 99):.1f}"])
        within = 100 * sum(r["ok"] for r in inside) / len(inside) if inside else float("nan")
        tex_rows.append(f"{tex_escape(CLIENT_TEX.get(c, c))} & {100 * np.mean([r['ok'] for r in g]):.1f} & "
                        f"{within:.1f} & {sum(r['ok'] for r in outside)}/{len(outside)} & {wrong} & "
                        f"{dec.mean():.1f}/{int(dec.max())} & {np.percentile(lat, 50):.1f} \\\\")
    lines += ["Decoded means the correct payload was returned. A wrong decode is a decode whose output "
              "did not match the payload hash; the client without checks returns it, the others reject it. "
              "Noticed means the client rejected a fragment or a decode.", ""]
    lines += table(["client", "retrievals", "decoded", "decoded within the guarantee",
                    "decoded beyond it", "had a wrong decode", "wrong payloads returned", "noticed",
                    "decodes (mean)", "decodes (max)", "wire bytes / payload", "p50 ms", "p99 ms"], rows)
    rows = []
    for mode in ordered(r["mode"] for r in I):
        for f in ordered(r["f"] for r in I):
            for c in clients:
                g = [r for r in I if (r["mode"], r["f"], r["client"]) == (mode, f, c)]
                if not g:
                    continue
                rows.append([mode, f, c, len(g), pct(np.mean([r["lost"] + r["f"] <= p for r in g])),
                             pct(np.mean([r["ok"] for r in g])),
                             pct(np.mean([r["outcome"] in ("silent_corruption", "hash_mismatch") for r in g])),
                             pct(np.mean([r["outcome"] in ("rejected", "unrecoverable") for r in g])),
                             f"{np.mean([r['decodes'] for r in g]):.2f}", max(r["decodes"] for r in g)])
    lines += ["By fault mode and number of faulty holders:", ""]
    lines += table(["mode", "faulty", "client", "retrievals", "within the guarantee", "decoded",
                    "wrong payload returned", "gave up", "decodes (mean)", "decodes (max)"], rows)
    fs = ",".join(str(f) for f in ordered(r["f"] for r in I))
    tex = [r"\begin{table}[t]", r"\centering",
           r"\caption{Retrieval with one crashed domain and $f\in\{" + fs + r"\}$ faulty holders per object ("
           + f"{len(I) // max(1, len(clients))}" + r" scenarios per client). None: no check (label: index"
           r" announced by the provider); Hash: payload hash only; Merkle: proof and holder check, then payload"
           r" hash (flex: valid fragments of another index accepted). Dec.: decoded (\%); Within: decoded"
           r" where $\ell+f\le n-k$ (\%); Beyond: decoded where not; Wrong: wrong payloads returned;"
           r" Decodes: per retrieval, mean/max.}",
           r"\label{tab:integrity}", r"\footnotesize", r"\setlength{\tabcolsep}{2pt}",
           r"\begin{tabular}{lrrrrrr}", r"\toprule",
           r"Client & Dec. & Within & Beyond & Wrong & Decodes & p50 ms \\", r"\midrule",
           *tex_rows, r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return lines, tex


def groups_section(run: Path) -> list:
    f = run / "groups.jsonl"
    if not f.exists():
        return []
    G = [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
    if not G:
        return []
    lines = ["## Bytes on both sides", "",
             "Per group of retrievals: fragment bodies and all bytes the client read (status lines, "
             "headers with proofs, bodies), against the bytes the live providers handed to their "
             "sockets. The difference is what was in flight when the client closed a cancelled "
             "request; failed writes are the providers' writes into connections the client had closed. "
             "Crashed or paused providers are not counted.", ""]
    rows = []
    for g in G:
        pay = g["payload_bytes"]
        rows.append([g["exp"], g.get("policy", "-"), g.get("size", "-"), g["outage"], g["strategy"],
                     g["retrievals"], ratio(g["client_body_bytes"], pay), ratio(g["client_wire_in"], pay),
                     ratio(g["server_bytes_out"], pay), g["server_bytes_out"] - g["client_wire_in"],
                     g["server_write_errors"], ratio(g["server_get_requests"], g["retrievals"])])
    lines += table(["experiment", "policy", "payload bytes", "outage", "strategy", "retrievals",
                    "client bodies / payload", "client wire / payload", "provider wire / payload",
                    "provider - client (bytes)", "failed writes", "requests answered per retrieval"], rows)
    return lines


def latency_section(rets: list, meta: dict):
    L = [r for r in rets if r["exp"] == "latency"]
    if not L:
        return [], []
    lc = meta["config"]["latency"]
    lines = ["## Latency over emulated wide-area links", "",
             f"Payload {human_size(int(lc['size']))}. Each provider waits the round-trip time of its true domain "
             f"({', '.join(str(x) for x in lc['rtt_ms_by_domain'])} ms for domains 0-{len(lc['rtt_ms_by_domain']) - 1}, "
             f"+- {lc.get('jitter_ms', 0)} ms) before answering and sends at most {lc['rate_mbps']} Mbit/s; "
             f"connection set-up is not delayed. Client timeout {lc['timeout_s']} s; the outage hits "
             f"domain {lc['domain']}.", ""]
    rows, tex_rows = [], []
    for policy in ordered(r["policy"] for r in L):
        for outage in ordered(r["outage"] for r in L):
            for strategy in ordered(r["strategy"] for r in L):
                g = [r for r in L if (r["policy"], r["outage"], r["strategy"]) == (policy, outage, strategy)]
                if not g:
                    continue
                lat = np.array([r["latency_ms"] for r in g])
                ok = [r for r in g if r["ok"]]
                p50_ok = f"{np.percentile([r['latency_ms'] for r in ok], 50):.0f}" if ok else "-"
                rows.append([policy, outage, strategy, len(g), pct(np.mean([r["ok"] for r in g])),
                             f"{np.percentile(lat, 50):.0f}", f"{np.percentile(lat, 95):.0f}",
                             f"{lat.max():.0f}", p50_ok, f"{np.mean([r['requests'] for r in g]):.1f}",
                             f"{np.mean([r['wire_in'] / r['size'] for r in g]):.2f}"])
                tex_rows.append(f"{tex_policy(policy)} & {outage} & {strategy} & "
                                f"{100 * np.mean([r['ok'] for r in g]):.0f} & {np.percentile(lat, 50):.0f} & "
                                f"{np.percentile(lat, 95):.0f} & {np.mean([r['wire_in'] / r['size'] for r in g]):.2f}"
                                r" \\")
    lines += table(["policy", "outage", "strategy", "retrievals", "decoded", "p50 ms", "p95 ms", "max ms",
                    "p50 ms (decoded only)", "requests", "wire bytes / payload"], rows)
    tex = [r"\begin{table}[t]", r"\centering",
           r"\caption{Retrieval over emulated wide-area links (" + human_size(int(lc["size"])) +
           r" payloads, one domain crashed or hung). Dec.: decoded (\%); p50, p95: latency in ms;"
           r" Bytes: bytes read per payload byte.}", r"\label{tab:latency}", r"\footnotesize",
           r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{lllrrrr}", r"\toprule",
           r"Policy & Outage & Read & Dec. & p50 & p95 & Bytes \\", r"\midrule",
           *tex_rows, r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return lines, tex


def persistence_section(rets: list) -> list:
    P = [r for r in rets if r["exp"] == "persistence"]
    if not P:
        return []
    lines = ["## Temporary unavailability and permanent loss", "",
             "Per domain: crash (processes killed), restart (fragments kept on disk), wipe (fragments "
             "deleted while the providers run), crash and restart again; the wiped fragments are then "
             "uploaded again before the next domain. Prediction: decodable iff at most n - k fragments are "
             "unavailable.", ""]
    rows = []
    for policy in ordered(r["policy"] for r in P):
        for phase in ordered(r["phase"] for r in P):
            g = [r for r in P if (r["policy"], r["phase"]) == (policy, phase)]
            rows.append([policy, phase, len(g), pct(np.mean([r["ok"] for r in g])),
                         pct(np.mean([r["predicted_ok"] for r in g])),
                         frac(sum(r["ok"] == r["predicted_ok"] for r in g), len(g))])
    lines += table(["policy", "phase", "retrievals", "decoded", "predicted", "agree"], rows)
    return lines


def machine_section(meta: dict):
    m = meta.get("machine")
    if not m:
        return [], []
    mem = f"{m['mem_total_kb'] / 2**20:.1f} GiB" if m.get("mem_total_kb") else "-"
    disk = ", ".join(str(x) for x in (m.get("data_dir_fs"), m.get("data_dir_device")) if x) or "-"
    if "data_dir_rotational" in m:
        disk += " (rotational)" if m["data_dir_rotational"] else " (non-rotational)"
    items = [("CPU", f"{m.get('cpu_model', '-')}, {m.get('logical_cpus', '-')} logical CPUs"),
             ("Memory", mem), ("Fragment store", disk), ("System", m.get("platform", "-")),
             ("Software", f"Python {m['python']}, NumPy {m['numpy']}, SciPy {m['scipy']}, "
                          f"zfec {m['zfec']} ({m.get('zfec_extension') or 'extension not found'})")]
    lines = ["## Machine", ""] + [f"- {key}: {value}" for key, value in items] + [""]
    tex = [r"\begin{table}[t]", r"\centering", r"\caption{Machine of the prototype runs. All providers and"
           r" the client run on this machine; links are loopback unless emulated.}", r"\label{tab:machine}",
           r"\footnotesize", r"\begin{tabular}{lp{0.64\columnwidth}}", r"\toprule",
           *[f"{key} & {tex_escape(value)} \\\\" for key, value in items],
           r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    return lines, tex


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
    p = d["n"] - d["k"]
    lines = ["# Prototype run", "",
             f"Commit {meta['git_commit']}, seed base {meta['seed_base']}, {d['m']} providers, "
             f"{d['G']} domains, RS({d['n']},{d['k']}), zfec {meta['zfec']}, "
             f"elapsed {meta['elapsed_s']} s.", ""]
    machine, tex_machine = machine_section(meta)
    integrity, tex_integrity = integrity_section(rets, p)
    latency, tex_latency = latency_section(rets, meta)
    lines += machine
    lines += codec_section(run)
    lines += outage_section(objs, rets)
    lines += faults_section(rets)
    lines += integrity
    lines += perf_section(objs, rets)
    lines += latency
    lines += groups_section(run)
    lines += persistence_section(rets)
    if (run / "provider_logs").exists():
        lines += ["Some providers wrote to stderr; see provider_logs/.", ""]
    text = "\n".join(lines)
    (run / "summary.md").write_text(text)
    if tex_integrity or tex_latency:
        (run / "tables_proto.tex").write_text("\n".join(tex_integrity + tex_latency + tex_machine))
    print(text)


if __name__ == "__main__":
    main()
