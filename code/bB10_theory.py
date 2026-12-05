"""Paper B (JRS version B), theory checks on the actual grid.
H2 (global identification from second moments): counts of
  (ii)  'pure interior' cells per variance group g: the cell and all its sample neighbours lie in group g, the cell and its neighbours
        have only links within a province, and every neighbour has degree >= 2;
  (iii) links of type k in {D, R} whose two end cells have cross-border links of type k only, at least one of them with a link within a province.
H5: links per segment in the sample by type and the effective number of segments (sum L_s)^2 / sum L_s^2.
Output ../results/B/theory_counts.json"""
import sys, os, json, collections, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
src = open('b10_checks.py').read(); sys.argv = ['b10_checks.py', 'none', '0.5', '0.0']
exec(src.split("qi = {q: k for k, q in enumerate(Q)}")[0])
cells = cells_for([preS, postS]); inS = np.zeros(n, bool); inS[cells] = True
lv = litv[cells]; edges = np.quantile(lv, np.linspace(0, 1, 6)[1:-1]); grp = -np.ones(n, int); grp[cells] = np.searchsorted(edges, lv, side='right')
nb = collections.defaultdict(list)   # cell -> [(neighbour, type, segment)]
for i, j, t, s in L:
    if inS[i] and inS[j]: nb[i].append((j, t, s)); nb[j].append((i, t, s))
def internal_only(i): return all(t == 'I' for _, t, _ in nb[i])
pure = collections.Counter()
for i in cells:
    if not nb[i] or not internal_only(i): continue
    if all(grp[j] == grp[i] and internal_only(j) and len(nb[j]) >= 2 for j, _, _ in nb[i]): pure[int(grp[i])] += 1
def types_of(i): return {t for _, t, _ in nb[i] if t != 'I'}
good = collections.Counter(); tot = collections.Counter(); segL = {'D': collections.Counter(), 'R': collections.Counter()}
for i, j, t, s in L:
    if not (inS[i] and inS[j]) or t == 'I': continue
    tot[t] += 1; segL[t][s] += 1
    if types_of(i) == {t} and types_of(j) == {t} and (any(x == 'I' for _, x, _ in nb[i]) or any(x == 'I' for _, x, _ in nb[j])): good[t] += 1
eff = lambda c: float(sum(c.values()) ** 2 / sum(v * v for v in c.values()))
deg0 = int(sum(1 for i in cells if not nb[i]))
out = dict(cells=len(cells), isolated_cells=deg0, pure_interior_by_group={str(g): pure.get(g, 0) for g in range(5)}, cells_by_group={str(g): int((grp[cells] == g).sum()) for g in range(5)},
           links_total=dict(tot), links_condition_iii=dict(good), segments_in_sample={k: len(v) for k, v in segL.items()}, effective_segments={k: eff(v) for k, v in segL.items()},
           links_per_segment_min_max={k: [min(v.values()), max(v.values())] for k, v in segL.items()})
json.dump(out, open('../results/B/theory_counts.json', 'w'), indent=1); print(json.dumps(out))
