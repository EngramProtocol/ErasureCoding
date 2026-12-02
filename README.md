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
| `ecp/policies.py` | policies B0 to B4 and two-domain variants; two-stage MILP solved with HiGHS through SciPy |
| `ecp/evaluate.py` | metrics against the true domains |
| `scripts/run_sim.py` | runs a grid of conditions, one JSON line per (session, policy) |
| `scripts/summarize.py` | per-policy tables and paired differences with confidence intervals over networks |
| `configs/` | condition grids (`e1e3.json`, `e4.json`) |
| `tests/` | checks against exhaustive enumeration on small instances |

## Policies

| Name | Information | Objective |
|---|---|---|
| B0 | none | random feasible set |
| B1 | declared label | fewest fragments in any declared domain |
| B2 | candidate sets, weight 1/(size of D[i]) per candidate | fewest expected fragments in any domain |
| B3 | candidate sets, weight 1 per candidate | fewest fragments that can lie in any domain |
| B4 | true domains (reference only) | fewest fragments in any true domain |
| B2t2, B3t2 | as B2, B3 | the same objectives over every pair of domains |

B1 to B4 and the variants solve the same two-stage problem: first minimise the
worst failure scenario, then minimise cost without giving up any of the stage-1
optimum. Every policy gets the same budget, solver and time limit.

## Seeds

Development and test seeds do not overlap (`--seed-set dev` or `--seed-set test`).
Test seeds are reserved for the pre-registered runs.

## Usage

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/run_sim.py --grid configs/e1e3.json --seed-set dev \
    --networks 10 --sessions 20 --workers 4 --out results/dev_e1e3
python scripts/summarize.py results/dev_e1e3
```
