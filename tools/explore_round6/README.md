# Exploratory analyses of round 6

These scripts read the round-6 results and are not part of the scored analysis in
`PREREG_round6.md`. Their output is reported as exploratory.

| script | what it checks |
|---|---|
| `zero_headroom.py` | corollary 3b object by object: at zero headroom an object is structurally uncertifiable exactly when some domain keeps fewer than n/G exactly described providers; observations are regenerated from the r6 seeds |
| `excess.py` | pre-placement excess of the cheapest set (MĐ6) against π_prot and π_unc, by cell |
| `misdescription.py` | group D: misdescribed providers in the placement, data loss with f above or within s_eff, largest-domain share among selected misdescribed providers |

Each takes the directory of the main grid:

```
python tools/explore_round6/zero_headroom.py results/dot6/main
python tools/explore_round6/excess.py results/dot6/main
python tools/explore_round6/misdescription.py results/dot6/main
```
