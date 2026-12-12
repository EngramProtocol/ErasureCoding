# Exploratory re-analysis of the round-2 test set

These scripts reproduce the numbers of the exploratory note of 12 December 2026
(research questions, propositions and verification plan). They reuse the round-2
test seeds, whose results were already known, so every number they produce is
exploratory. The confirmatory tests are in round 6 (`PREREG_round6.md`).

Run from the repository root, with the round-2 test results in `results/dot2/test`:

```bash
python tools/explore_round2/features.py . results/dot2/test feat_r2.csv.gz
python tools/explore_round2/analyze.py feat_r2.csv.gz > summary_r2.txt
python tools/explore_round2/classify.py . results/dot2/test feat_r2.csv.gz > classify_r2.txt
python tools/explore_round2/replaced.py . results/dot2/test > replaced_r2.txt
python tools/explore_round2/zero_headroom.py . results/dot2/test > zero_headroom_r2.txt
```

| Script | Output |
|---|---|
| `features.py` | Regenerates every network and observation from the seeds and checks the recorded L1, L2 and number of misdescribed providers of all 620,000 placements. Then writes one row per object: exposure and worst-case counts of the cheapest set, and the paired costs C0, C3, C4. |
| `analyze.py` | Price split with network bootstrap. Excess of the cheapest set over the cap. Tightness of the averaging (exposure) bound. Misdescribed providers in placements. Effective margin and violations. |
| `classify.py` | Re-solves every uncertified worst-case placement without the budget. Splits them into structural and budget causes. Checks that the targets (t = 1, s = 4) and (t = 2, s = 2) fail on the same objects. |
| `replaced.py` | Providers each placement takes outside the cheapest set, with ties resolved in the placement's favour. |
| `zero_headroom.py` | Objects in which some domain has fewer than two exactly described providers, and the exact probability under the generator. |

`features.py` takes about one minute and `classify.py` about three minutes on one core.
