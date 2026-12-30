# Beat the slime mould — entry

`entry.py` designs a railway from population cells and population peaks only:
a population-snapped Steiner candidate mesh, a corridor skeleton, then greedy
add/prune local search trading track length against population within 1 km,
peak-to-peak detour, and bridge track that would strand a peak. Several
deterministic parameter settings are tried; the shortest network meeting the
coverage/detour/cut-off targets with margin is kept.

Run: `python entry.py city.json network.json` (numpy + scipy only).
