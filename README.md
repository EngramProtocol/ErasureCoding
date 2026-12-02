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
| `configs/` | condition grids (`e1e3.json`, `e4.json` for round 1, `dot2.json` for round 2) |
| `scripts/score_prereg.py` | scores the criteria of `PREREG.md` on a run directory |
| `PREREG.md` | pre-registered hypotheses and thresholds for round 2 |
| `tests/` | checks against exhaustive enumeration on small instances |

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

Development and test seeds do not overlap (`--seed-set dev` or `--seed-set test`).
Test seeds are reserved for the pre-registered runs.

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
