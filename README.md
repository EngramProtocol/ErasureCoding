# ErasureCoding

Simulation code for placing erasure-coded fragments on storage providers whose
failure domain is only known up to a set of candidate domains.

An object is encoded into `n` fragments, any `k` of which decode it. A failure
domain is a group of providers that can stop serving together because they
share infrastructure. Each provider `i` has a true domain `g[i]`, but a placement
policy only observes a candidate set `D[i]` and a declared label drawn from it.
The worst-case policy counts a provider toward every domain in `D[i]`, which
yields a checkable condition: if at most `n - k` selected providers can lie in
any one domain (or any two domains, for the two-domain variant), the object stays
decodable after that failure, as long as every `D[i]` contains the true domain.

## Layout

| Path | Content |
|---|---|
| `ecp/generator.py` | synthetic networks, observed candidate sets, declared labels, costs, budgets |
| `ecp/model.py` | worst-case fragment loss and decodability certificates for one or two failed domains |
| `ecp/policies.py` | information models B1 to B4, min-max and cap rules, random B0; integer programs solved with HiGHS through SciPy |
| `ecp/evaluate.py` | metrics against the true domains |
| `scripts/run_sim.py` | runs a grid of conditions, one JSON line per (session, policy) |
| `scripts/summarize.py` | per-policy tables, cap-rule tables and paired differences with bootstrap intervals over networks |
| `configs/` | condition grids (`e1e3.json`, `e4.json` for round 1, `dot2.json` for round 2, `dot6.json` and `dot6_scale.json` for round 6) and prototype runs (`e5.json`, `e5b.json`) |
| `scripts/score_prereg.py` | scores the criteria of `PREREG.md` on a run directory |
| `PREREG.md` | pre-registered hypotheses and thresholds for round 2 |
| `ecp/proto/` | prototype of the storage path: zfec coding, Merkle commitments, provider processes, verified retrieval |
| `scripts/run_proto.py` | rounds 3 and 5 (E5, E5b): runs placements through the prototype under crashed, paused, wiped and faulty providers |
| `scripts/summarize_proto.py` | tables for a prototype run (Markdown, and LaTeX for round 5) |
| `tools/zfec_repeated_numbers.py` | records what zfec does when a share number is repeated |
| `scripts/analyze_paper.py` | round 4: paper metrics, cost split, figures and LaTeX tables from a round-2 run |
| `scripts/analyze_round6.py` | round 6: correctness checks, scored hypotheses and tables of `PREREG_round6.md` |
| `PREREG_round6.md` | pre-registered hypotheses and thresholds for round 6 |
| `tools/explore_round2/` | exploratory re-analysis of the round-2 test set (note of 12 December 2026) |
| `tests/` | checks against exhaustive enumeration on small instances; prototype tests |

## Policies

Information models (how a provider counts toward a scenario of failed domains):

| Name | Information | Count of provider i |
|---|---|---|
| B1 | declared label | 1 if its declared label failed |
| B2 | candidate sets | share of its candidate domains that failed |
| B3 | candidate sets | 1 if any of its candidate domains failed |
| B4 | true domains (reference only) | 1 if its true domain failed |

Decision rules:

- min-max (`B1` to `B4`, `B2t2`, `B3t2`): minimise the largest count over all
  scenarios of one (or two) failed domains, then the cost at that optimum.
- cap (`B1.t1s0` to `B4.t2s4`): the cheapest set within the budget whose count
  stays at most n - k - s in every scenario of t failed domains. If none exists,
  the rule makes no claim and returns its min-max set.
- `B0`: a random set within the budget.

A claimed `B3` cap set is certified: if every candidate set contains the true
domain, the object survives any t failed domains with s fragments to spare, and
it stays decodable when up to s selected providers are misdescribed.

## Seeds

Development, test and round-6 seeds do not overlap (`--seed-set dev`, `test` or `r6`,
bases 1000, 2000 and 3000). Test seeds were reserved for the round-2 runs and r6
seeds for the round-6 runs.

## Usage

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v

# round 2, development seeds
python scripts/run_sim.py --grid configs/dot2.json --seed-set dev \
    --networks 10 --sessions 20 --workers 4 --out results/dot2/dev
python scripts/summarize.py results/dot2/dev

# round 2, test seeds, only after the tag ec-prereg-v1
python scripts/run_sim.py --grid configs/dot2.json --seed-set test \
    --networks 20 --sessions 50 --workers 4 --out results/dot2/test
python scripts/summarize.py results/dot2/test
python scripts/score_prereg.py results/dot2/test
```

## Prototype (round 3, E5)

The prototype checks that the model's prediction holds on a real storage path.
Every provider of a simulated network runs as its own process on 127.0.0.1
(64 processes, ports 19100 to 19163 by default) and keeps its fragments on
disk. An object is encoded with zfec into RS(16,10) fragments and committed
with a Merkle root; fragment j goes to the j-th selected provider with its
proof. Retrieval checks each fragment's proof and the provider's index before
decoding, then checks the payload hash.

Placements come from the same selector and seeds as `run_sim.py`. With
`"seed_set": "test"` they are the round-2 test placements for the first 5
networks and 10 sessions, and `--records` compares them with a round-2 run.

| Experiment | What happens |
|---|---|
| codec | one 1 MiB payload decoded from all 8008 subsets of 10 out of 16 fragments |
| outage | every object retrieved with each single domain and each pair of domains crashed (SIGKILL); each outcome is compared with the prediction from the true domains |
| faults | one crashed domain plus 1 or 2 faulty holders per object (corrupt fragment, wrong index, another fragment served as its own), with and without verification |
| perf | payloads of 256 KiB, 1 MiB and 4 MiB with no outage, a crashed domain or a paused domain (SIGSTOP), lazy and eager retrieval |

```bash
pip install -r requirements.txt          # adds zfec
python -m unittest discover -s tests -v
python scripts/run_proto.py --config configs/e5.json --out results/dot3/e5 \
    --records results/dot2/test
python scripts/summarize_proto.py results/dot3/e5
```

The run needs no network access beyond 127.0.0.1. If it is interrupted, stop
leftover providers with `pkill -f ecp.proto.provider`; `--base-port` moves the
port range if 19100 to 19163 is taken.

## Prototype additions (round 5, E5b)

`configs/e5b.json` reruns part of the prototype with five clients and records
where the bytes go; the codec and outage parts of round 3 are not repeated.
The integrity experiment uses the same objects and the same faulty holders as
the round-3 faults experiment.

| Client | Check |
|---|---|
| `none` | no proof and no payload hash; fragments are taken at the index the manifest gives their holder, and the first decode is returned |
| `none_label` | as `none`, but fragments are taken at the index the provider announces (the client without checks of round 3) |
| `hash` | no proof; the payload is compared with the hash in the manifest, and after a mismatch the client decodes other k-subsets as more fragments arrive (at most C(n,k) decodes) |
| `merkle` | the proof must verify at the index the provider announces, and that index must be the one the manifest gives the provider; then the payload hash |
| `merkle_flex` | as `merkle`, but a valid fragment of another index is used for that index (`"foreign": "accept"`) |

A client without proofs has to take the index of a fragment from somewhere.
Taking it from the manifest makes a `duplicate` holder mislead it; taking the
one the provider announces makes a `wrong_index` holder mislead it instead.
Both are run. `"verify": false` in a round-3 configuration still selects the
announced index, so `configs/e5.json` keeps the behaviour of round 3.

| Experiment | What happens |
|---|---|
| integrity | one crashed domain plus 1 or 2 faulty holders per object (corrupt, wrong_index, duplicate) for B1 (1,0), B3 (1,0) and B3 (1,2); every scenario is retrieved by the five clients |
| perf | as in round 3, with byte counters on the client and on the providers for every group of retrievals |
| latency | 1 MiB objects of the same three placements over emulated wide-area links: each provider waits the round-trip time of its true domain (10 to 160 ms, plus or minus 5 ms) before answering and sends at most 50 Mbit/s; no outage, a crashed domain or a hung domain; lazy and eager reads |
| persistence | for each domain: crash, restart (fragments kept on disk), wipe (fragments deleted), crash and restart again, then upload the wiped fragments again |

New outputs: `groups.jsonl` (bytes read by the client against bytes the live
providers handed to their sockets, per group), the machine and library builds
in `run_meta.json`, the manifest digest and padding of every object, and
`tables_proto.tex` from the summary script.

```bash
python scripts/run_proto.py --config configs/e5b.json --out results/dot5/e5b \
    --records results/dot2/test
python scripts/summarize_proto.py results/dot5/e5b
python tools/zfec_repeated_numbers.py    # what zfec does with a repeated share number
```

The emulation delays each fragment response at the provider; connection
set-up is not delayed, the client's own link is not limited, and all
processes share one machine. The latency numbers compare read schedules and
placements under the same conditions; they are not the latency of a deployed
system. `codec.decode` refuses repeated or out-of-range share numbers because
zfec documents only distinct shares as input; the tool records what zfec does
otherwise.

## Paper analysis (round 4)

`analyze_paper.py` re-reads the round-2 test records; nothing is simulated again.
Notation follows the paper: r failed domains, s spare fragments, p = n - k.

* Certified objects, objects that fall back to min-max, and unresolved solves
  are counted separately. Coverage is certified over requested; the violation
  rate is over certified objects only; correct coverage is certified and
  protected over requested; the deployed loss evaluates every stored object
  under the fallback policy. "Lost" means at least one r-domain combination
  makes the object undecodable; the share of failing combinations is reported
  next to it.
* The extra cost of the worst-case rule is split per object into protection
  (C4 - C0)/C0 and uncertainty (C3 - C4)/C0, on the objects where the worst-case
  rule and the oracle are both certified with an optimal solve, and only for
  conditions whose candidate sets contain the true domain.
* Every interval resamples networks with all their objects and rules
  (2000 resamples, seed 12345); intervals are per comparison.
* H3 is also judged at the original 10% threshold. Figure 5 is exploratory.

```bash
pip install -r requirements.txt          # adds matplotlib
python scripts/analyze_paper.py results/dot2/test --out results/dot4
```

## Round 6: value of failure-domain information

Round 6 tests the propositions and hypotheses of `PREREG_round6.md` on new seeds
(`--seed-set r6`).

* `observe_nested` (in `ecp/generator.py`) draws all its random numbers before the
  ambiguity level is applied. A higher level therefore only adds candidates, and the
  uniform and dominant distractor structures share the ambiguous providers and their
  set sizes. Conditions with the same network type see the same objects.
* `make_network(..., cost_model="big_cheap")` halves the costs of the largest
  domain from the same random draws.
* `run_sim.py` writes `<condition>.objects.jsonl.gz` with features of each object
  computed before any optimisation. These are the exposure and the worst-case counts
  of the cheapest set (random tie-breaking), under the candidate sets and under the
  true domains.
* When a cap rule finds no set within the budget, `run_sim.py` solves the same cap
  problem without the budget. This separates structural limits (`free_status` 2)
  from budget limits.
* `evaluate` adds `wrong_big`, `amb_selected`, `expo1`, `expo2`, `big_listed` and
  `wrong_big_listed`. Records also carry `outside_cheap`: the providers taken outside
  the cheapest set, with ties resolved in the placement's favour.

```bash
# after the tag ec-prereg-r6
python scripts/run_sim.py --grid configs/dot6.json --seed-set r6 \
    --networks 20 --sessions 50 --workers 6 --out results/dot6/main
python scripts/run_sim.py --grid configs/dot6_scale.json --seed-set r6 \
    --workers 6 --out results/dot6/scale
python scripts/analyze_round6.py --main results/dot6/main --scale results/dot6/scale \
    --out results/dot6/analysis
```
