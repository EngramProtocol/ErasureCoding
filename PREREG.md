# Pre-registration, round 2

Written on 2 December 2026, before the advisor has reviewed the round-1 report.
The commit that adds this file is tagged `ec-prereg-v1` before the first job on
the test seeds. Any change to definitions, cells or thresholds after the tag is
reported as exploratory.

## Question

An object is encoded into n fragments, any k of which decode it, and placed on
n providers within a budget. A placement rule promises that the object
survives any t simultaneous failed domains with s fragments to spare. Each
provider's domain is only known up to a candidate set. How often does the
promise hold when the rule counts providers by their declared label, by the
expected count over the candidate set, or by the worst case over the candidate
set, and what does a promise that holds cost?

## Design

Rules (`ecp/policies.py`). For information model B1 (declared label), B2
(expected count), B3 (worst case) and B4 (true domain, reference only), the cap
rule `B<j>.t<t>s<s>` selects the cheapest n providers within the budget such
that, in every scenario of t failed domains, the count seen by the model is at
most n − k − s. If no such set exists, the rule makes no claim and returns its
min-max set. B0 (random feasible set) and the min-max rules B1 to B4 are run
for reference.

Grid: `configs/dot2.json`. Twenty conditions: E1 (two), E2 (six), E3 (eight)
and E4 (`E4_m128`, `E4_G16`, `E4_rs32`, `E4_b80`). Thirty-one policies per
object: B0, min-max B1 to B4, cap rules of B1 to B3 with t = 1, s = 0 to 4 and
with t = 2, s = 0 to 2, and B4 with t = 1, 2 and s = 0.

Seeds: test seed set (base 2000), networks 0 to 19, 50 sessions each, so 1,000
objects per condition. Development seeds (base 1000) were used in rounds 1 and 2
to choose the design and the thresholds below; they are not used for scoring.

Solver: HiGHS through SciPy, 5 s per problem.

## Definitions

For one object and one cap rule:

- claimed: the rule found a set within its cap.
- lost_t: with the true domains, some set of t failed domains removes more than
  n − k fragments of the selected set.
- broken: claimed and lost_t.
- false-assurance rate of a rule in a condition: broken objects divided by
  claimed objects.
- relative cost: selected cost divided by the cost of the n cheapest providers,
  minus 1.

Intervals are 95% percentile bootstrap intervals over networks (2,000
resamples, seed 12345). Ratios and means are pooled over the objects of the
resampled networks. `scripts/score_prereg.py` computes every criterion.

## Hypotheses and thresholds

**H1, implementation check.** In every E1, E2 and E4 condition, no object
claimed by a B3 or B4 cap rule is broken, for any (t, s). This follows from the
certificate lemma when candidate sets contain the true domain. Pass: zero broken
objects over all such cells.

**H2, same promise with weaker information.** False-assurance rate of
`B1.t<t>s0` and `B2.t<t>s0` in five cells: `E2_skw_a50` with t = 1 and t = 2,
`E4_m128` with t = 1 and t = 2, and `E2_bal_a50` with t = 2. Pass for each cell
and rule: lower bound above 0.10. Ten criteria.

**H3, price of a one-domain certificate.** Relative cost of `B3.t1s0` over its
claimed objects in each of the six E2 conditions. Pass: upper bound at most
0.12. Six criteria.

**H4a, bound under misinformation.** Over all records of the run, for t = 1
and t = 2: realised loss ≤ certified worst case L_t + f, where f is the number
of selected providers whose candidate set misses the true domain. Pass: zero
violations.

**H4b, a margin buys tolerance to misinformation.** In `E3_skw_w15r` and
`E3_skw_w15c`, the paired difference in lost_1 over all objects between
`B3.t1s2` and `B3.t1s0`. Pass: upper bound below −0.05. Two criteria.

## Predictions

| criterion | probability of passing |
|---|---|
| H1 | 0.99 |
| H2, each cell | 0.97; all ten about 0.85 |
| H3, balanced cells | 0.99 each |
| H3, skewed cells | 0.80 each; all six about 0.55 |
| H4a | 0.99 |
| H4b, each cell | 0.90 |

## How the results decide the message

- H1 or H4a fails: an implementation or modelling error. No claims until it is
  found.
- H2 and H3 pass: under the same promise only the worst-case rule keeps it, and
  a one-domain certificate costs little.
- H2 passes and H3 fails in some cells: the protection result stands; the cost
  is reported as measured, without the claim that it is small.
- H2 fails: the effect of the information model is not robust, and the paper
  reports the limits of protection under uncertainty.
- H4b supports the section on margins and misinformation. If it fails, that
  section reports the bound (H4a) only.

## Exploratory analyses (no thresholds)

B3 against B1 and B2 under the same rule in E3; claim rates and cost of the
two-domain certificate (`B3.t2s0`); the B3 frontier over s; the gap between B3
and B4 (price of uncertainty); E4 sensitivity; min-max rules; solve times.

## Development values used to set the thresholds

Development seeds, 10 networks × 20 sessions per condition, same code as the
tag.

| criterion | cell | estimate | 95% interval |
|---|---|---|---|
| H1 | 120 cells | 0 broken | |
| H2 | E2_skw_a50, B1.t1s0 | 0.505 | 0.265 to 0.770 |
| H2 | E2_skw_a50, B2.t1s0 | 0.545 | 0.305 to 0.795 |
| H2 | E2_skw_a50, B1.t2s0 | 0.950 | 0.915 to 0.980 |
| H2 | E2_skw_a50, B2.t2s0 | 0.855 | 0.775 to 0.935 |
| H2 | E4_m128, B1.t1s0 | 0.790 | 0.650 to 0.920 |
| H2 | E4_m128, B2.t1s0 | 0.670 | 0.505 to 0.845 |
| H2 | E4_m128, B1.t2s0 | 0.895 | 0.780 to 0.985 |
| H2 | E4_m128, B2.t2s0 | 0.915 | 0.780 to 1.000 |
| H2 | E2_bal_a50, B1.t2s0 | 0.445 | 0.260 to 0.635 |
| H2 | E2_bal_a50, B2.t2s0 | 0.370 | 0.190 to 0.575 |
| H3 | E2_bal_a25 | 0.001 | 0.000 to 0.002 |
| H3 | E2_bal_a50 | 0.002 | 0.001 to 0.003 |
| H3 | E2_bal_u10 | 0.001 | 0.000 to 0.002 |
| H3 | E2_skw_a25 | 0.051 | 0.018 to 0.090 |
| H3 | E2_skw_a50 | 0.071 | 0.029 to 0.115 |
| H3 | E2_skw_u10 | 0.065 | 0.025 to 0.111 |
| H4a | 124,000 records | 0 violations | |
| H4b | E3_skw_w15r | −0.265 | −0.410 to −0.130 |
| H4b | E3_skw_w15c | −0.175 | −0.305 to −0.060 |

The H3 threshold was first set at 0.10. With 10 development networks the upper
bounds in two skewed cells were 0.115 and 0.111, so it was raised to 0.12 before
the tag; with 20 test networks the intervals should be about 30% narrower.
