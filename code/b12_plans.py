"""Paper B (JORS): sampler of feasible merger plans for randomisation inference.
Feasible plan: the 11 provinces left unchanged in 2025 stay unchanged; the other 52 old provinces are partitioned into groups that
(i) have the same multiset of group sizes as the actual plan (2- and 3-province groups) and (ii) are connected in the contiguity graph of
the old provinces (results/segments.csv: two provinces are adjacent if they share a border segment; plus Ho Chi Minh city -
Ba Ria - Vung Tau, which border each other across water).
Sampler: randomised greedy growth with restarts. Repeatedly pick the unassigned province with the fewest unassigned neighbours (ties at
random), draw a size from the remaining multiset, and grow a connected group by adding random unassigned neighbours; restart the plan
if a group cannot be completed. The sampler draws from the feasible set but not uniformly; distinct plans are kept.
Output ../results/plans.json: {"actual": [...groups...], "plans": [[...groups...], ...]} (groups as sorted lists of province names)."""
import json, random, sys, collections, pandas as pd
from prov_codes import OLD2NEW
NPL = int(sys.argv[1]) if len(sys.argv) > 1 else 2000; random.seed(int(sys.argv[2]) if len(sys.argv) > 2 else 11)
seg = pd.read_csv('../results/segments.csv'); adj = collections.defaultdict(set)
for a, b in zip(seg.prov_a, seg.prov_b): adj[a].add(b); adj[b].add(a)
# Ho Chi Minh city and Ba Ria - Vung Tau share a boundary across water (Can Gio); their nearest land cells are two cells apart,
# so the rook-cell segment list has no segment between them. Added so that the actual plan is feasible.
adj['Ho Chi Minh city'].add('Ba Ria - Vung Tau'); adj['Ba Ria - Vung Tau'].add('Ho Chi Minh city')
groups = collections.defaultdict(list)
for o, nw in OLD2NEW.items(): groups[nw].append(o)
actual = sorted(sorted(g) for g in groups.values() if len(g) > 1); merged = sorted(p for g in actual for p in g)
sizes = sorted(len(g) for g in actual); print('merged provinces', len(merged), 'groups', len(actual), 'sizes', collections.Counter(sizes))
def connected(g):
    g = set(g); seen = {next(iter(g))}; st = list(seen)
    while st:
        x = st.pop()
        for y in adj[x] & g:
            if y not in seen: seen.add(y); st.append(y)
    return seen == g
assert all(connected(g) for g in actual), 'actual plan not connected in the segment graph'
M = set(merged)
def draw():
    for _ in range(10000):
        un = set(M); rem = list(sizes); plan = []; ok = True
        while un:
            deg = {p: len(adj[p] & un) for p in un}; mn = min(deg.values()); p = random.choice([q for q in un if deg[q] == mn])
            s = random.choice(rem); g = [p]; frontier = set(adj[p] & un) - {p}
            while len(g) < s and frontier:
                q = random.choice(sorted(frontier)); g.append(q); frontier |= (adj[q] & un); frontier -= set(g)
            if len(g) < s: ok = False; break
            rem.remove(s); un -= set(g); plan.append(sorted(g))
        if ok: return sorted(plan)
    raise RuntimeError('no plan')
seen = set(); plans = []; tries = 0
key = lambda pl: tuple(tuple(g) for g in pl)
seen.add(key(actual))
while len(plans) < NPL and tries < 50 * NPL:
    pl = draw(); tries += 1
    if key(pl) not in seen: seen.add(key(pl)); plans.append(pl)
json.dump(dict(actual=actual, plans=plans, tries=tries, sizes=sizes, unchanged=sorted(set(OLD2NEW) - M)), open('../results/plans.json', 'w'))
share = sum(1 for pl in plans for g in pl if g in actual) / (len(plans) * len(actual))
print('plans', len(plans), 'draws', tries, '| share of actual groups reproduced in sampled plans', round(share, 3))
