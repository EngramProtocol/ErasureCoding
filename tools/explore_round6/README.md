# Exploratory analyses of round 6

These scripts read the round-6 results and are not part of the scored analysis in
`PREREG_round6.md`. Their output is reported as exploratory.

| script | what it checks |
|---|---|
| `zero_headroom.py` | the zero-headroom corollary object by object: at zero headroom an object is structurally uncertifiable exactly when some domain is the single candidate of fewer than n/G providers; observations are regenerated from the r6 seeds, for groups A and B and for group D |
| `excess.py` | pre-placement excess of the cheapest set (replacement bound) against π_prot and π_unc, by cell and over the distinct settings of network, code, G and t |
| `misdescription.py` | group D: misdescribed providers in the placement, data loss with f above or within s_eff, largest-domain share among selected misdescribed providers |

Each takes the directory of the main grid:

```
python tools/explore_round6/zero_headroom.py results/dot6/main
python tools/explore_round6/excess.py results/dot6/main
python tools/explore_round6/misdescription.py results/dot6/main
```
