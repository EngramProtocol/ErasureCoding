# Pre-registration, round 6

Written on 12 December 2026. The commit that completes the round-6 code (this
file, the grids, `scripts/analyze_round6.py` and the tests) is tagged
`ec-prereg-r6` before the first job on the round-6 seeds (seed set `r6`,
base 3000). Any change to definitions, cells or thresholds after the tag is
reported as exploratory.

The thresholds below were chosen after the round-2 test data had been
re-analysed (exploratory note of 12 December 2026) and after a check of the
round-6 grid on the development seeds (base 1000) on 12 December 2026. From now
on the round-2 test seeds and the development seeds play the role of development
data, and the r6 seeds have never been used.

The development check changed three statements of the 12 December note:
- **H6.2.** An absolute bound of 5 points on the one-domain price of uncertainty failed. On the skewed network at 50% the development networks gave 4.6 [3.2; 5.8]. The bound is replaced by a ratio to the two-domain price.
- **H6.3.** The skewed network at 50% gave Δ = 4.4 [−0.8; 9.7] on the development networks, against 9.6 [3.3; 16.1] on the round-2 test networks. Its sign is therefore not scored. The reason is that π_prot of the skewed network varies strongly between samples of 20 networks: 25.1 against 15.8 points at t = 2.
- **Misdescription.** The share of the largest domain among the misdescribed providers chosen by B3 did not differ from that of a random placement (difference 0.01 [−0.02; 0.04]). That mechanism is dropped from the hypotheses. The alternative, that misdescribed providers rarely list the crowded domain, is reported as exploratory.

## Question

How much is failure-domain information worth when a placement must carry an
explicit protection target, and which features of the information decide it?
The propositions behind the hypotheses are proven separately. Here they are only
checked for correct implementation. They are:
- certificate if and only if L_r(S) ≤ n − k − s;
- monotonicity in the candidate sets, r and s;
- the exposure bound L_r(S) ≥ Σ φ_r(|D_i|);
- the zero-headroom corollary;
- the exact-information limit;
- the replacement bound.

## Design

Grids: `configs/dot6.json` (25 conditions) and `configs/dot6_scale.json`
(6 conditions).

Seeds:
- main grid: seed set `r6`, networks 0 to 19, 50 objects each;
- scale grid: networks 0 to 4, 20 objects each.

Generator: conditions in groups A, B and S use `observe_nested`. All of its
random numbers are drawn before the ambiguity level, the structure and the order
are applied. Within one network type, these conditions therefore share networks
and observation seeds:
- a higher ambiguity level only adds candidates;
- the two distractor structures differ only in which domains are distractors;
- B_*_rs8, A_*_50u and B_*_rs12 see the same objects.

Group D uses the generator of rounds 1 to 5.

| Group | Conditions | Purpose |
|---|---|---|
| A | balanced and skewed networks; uniform ambiguity at 0, 25, 37.5, 50 and 75%; dominant-domain distractors at 25 and 50% | level and structure of ambiguity |
| B | 50% ambiguity, uniform structure: RS(16,8), RS(16,12), G = 16, big-domain-cheaper costs (skewed only), cheapest-providers-ambiguous order | generality |
| D | skewed network, 25% ambiguity, 15% misdescribed providers, random or concentrated | misdescription |
| S | skewed, 50% ambiguity; (m, G) = (256,16), (512,16), (512,32), (1024,32), (1024,64), (256,64) | solve time |

Policies:
- A and B: B0, B3 cap rules with t = 1, 2 and s = 0, 1, 2, and B4 with t = 1, 2 and s = 0.
- A at 25 and 50% uniform also run B1 and B2 with t = 1, 2 and s = 0.
- D: B3 with t = 1, s = 0 to 4 and t = 2, s = 0 to 2, plus B0 and B4.
- S: B3 and B4 with t = 1, 2 and s = 0.

Solver: HiGHS through SciPy, 5 s per call. When a cap rule finds no set within
the budget, the same cap problem is solved again without the budget.

## Definitions

C0 is the cost of the n cheapest providers. C3 and C4 are the costs of the
claimed B3.t{r}s0 and B4.t{r}s0 sets of the same object. An object is paired at r
when both rules claim. On paired objects:
- π_prot = 100 (C4 − C0)/C0;
- π_unc = 100 (C3 − C4)/C0;
- Δ = π_unc − π_prot.

Estimates and intervals:
- Every estimate is the mean over pooled objects.
- Intervals are 95% percentile bootstrap intervals over the 20 networks (2,000 resamples, seed 12345).
- Comparisons between two conditions or two rules on the same objects use the per-object difference. Objects are matched by (network, session), and the same network resamples are used.

An unclaimed cap record is:
- *structural* if the budget-free problem is infeasible (status 2);
- *budget* if the budget-free optimum exceeds B;
- *unresolved* otherwise.

Pre-placement features (exposure and worst-case counts of the cheapest set, with
32 random tie-breaks) come from `<condition>.objects.jsonl.gz`.

## Correctness checks

These follow from the propositions. Any nonzero count is a bug. It is fixed and
the whole round is rerun.

- **K1.** C0 ≤ C4 ≤ C3 on every paired object of groups A and B, for r = 1, 2.
- **K2.** Group A, uniform structure, the five levels of one network type. For each object, r and s:
  - a claim at a higher level implies a claim at every lower level;
  - when both claim, C3 is not lower at the higher level;
  - the mean worst-case count of the cheapest set under the candidate sets is not lower at the higher level.
- **K3.** B_*_rs8, A_*_50u and B_*_rs12 on the same objects, for each r and s with the same s. A claim with fewer parity fragments implies a claim with more parity fragments. In the order RS(16,8), RS(16,10), RS(16,12), the claimed C3 and C4 do not decrease.
- **K4.** No claimed B3 object in groups A and B loses data under the true domains.
- **K5.** In group D, no claimed B3 object with f ≤ s_eff loses data, where s_eff = n − k − L_r(S).
- **K6.** Every claimed cap record has solver status 0. Every unclaimed one has status 2 in the budget-limited problem. Time-limit statuses are counted and reported, but are not failures.

## Hypotheses

Each hypothesis is supported only if every listed cell passes.

**H6.1 (one versus two failed domains).** Group A, uniform structure, α ∈ {25, 37.5, 50, 75}%, both network types (8 cells). On objects paired at both r, the 95% interval of the mean of π_unc(r = 2) − π_unc(r = 1) lies above 0.

**H6.2 (one failed domain is much cheaper).** Group A, uniform structure, α ∈ {25, 37.5, 50}%, both network types (6 cells). On objects paired at both r, take the ratio of pooled sums Σπ_unc(r = 1)/Σπ_unc(r = 2). Its upper 95% bound is below 1/3.

**H6.3 (concentration and the sign of Δ).** r = 2, uniform structure. All of the following hold:
- (a) Δ has a 95% interval above 0 in the balanced network at α = 25% and at α = 50%.
- (b) Δ has a 95% interval below 0 in the skewed network at α = 25%.
- (c) π_unc(skewed) − π_unc(balanced) has a 95% interval above 0 at α = 25% and at α = 50%. The two network types do not share networks, so this uses independent network resamples.

**H6.4 (overlap structure).** α = 50%, both network types, r = 1 and r = 2 (4 cells). For dominant minus uniform distractors on the same objects, both of the following hold:
- (a) the mean worst-case count of the cheapest set under the candidate sets has a 95% interval above 0;
- (b) π_unc, on objects paired at r in both structures, has a 95% interval above 0.

**H6.5 (headroom).**
- (a) At r = 2, for both network types, π_unc(RS(16,8)) − π_unc(RS(16,10)) on objects paired in both has a 95% interval below 0.
- (b) At r = 2 and s = 0, RS(16,12) has zero headroom. Its share of structurally uncertified objects lies within 3 binomial standard errors of the share predicted before the run, for both network types. The prediction is the exact probability that some domain is left with fewer than n/G = 2 exactly described providers, when round(0.5·m) providers drawn uniformly are ambiguous.

**H6.6 (misdescription).**
- (a) In both D conditions, the mean of f(B3.t1s4) − f(B0) on objects where B3.t1s4 claims has a 95% interval above 0. Here f is the number of misdescribed providers in the placement.
- (b) At r = 1 and s = 0, among claimed B3 objects with f > s_eff, the violation rate in D_skw_w15c minus that in D_skw_w15r has a 95% interval above 0. Both conditions use the same networks, so they share the network resamples.

## Reported without thresholds

The following are exploratory and are never scored:
- Δ and π_unc at α = 37.5 and 75%, Δ in the skewed network at 50%, and the interval of α in which Δ changes sign;
- in group D, the share of candidate sets that list the largest domain, for misdescribed and for correctly described providers, in the network and in the placements of B0 and B3;
- dominant structure at 25%;
- G = 16, big-domain-cheaper costs and the cheapest-providers-ambiguous order;
- B1 and B2 coverage, violation and cost;
- the three states of every unclaimed cap record;
- pre-placement excess of the cheapest set against prices and replacements;
- the scale grid: median, p95, p99 and maximum of the cap solve time, and status shares per (m, G, t, rule).

No hypothesis is retested on other seeds after the result is known.
