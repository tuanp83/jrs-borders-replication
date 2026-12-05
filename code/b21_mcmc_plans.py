"""Paper B (JRS): Metropolis-Hastings sampler of feasible merger plans with a uniform target, to check the greedy sampler of b12.
State: a partition of the 52 merged old provinces into connected groups with the actual sizes (17 x 2, 6 x 3); the 11 unchanged
provinces are fixed. Move: pick a province p uniformly, then a neighbour q of p in another group uniformly; swap p and q (group sizes are
preserved); reject if either new group is disconnected. Hastings ratio for the unordered swap:
[1/n_p' + 1/n_q'] / [1/n_p + 1/n_q], n_x = number of neighbours of x in other groups (primes: after the swap). The stationary
distribution is uniform on the feasible plans reachable from the actual plan. Burn-in and thinning from argv (defaults 100,000 and 2,000 steps).
Output ../results/plans_mcmc.json (same layout as plans.json)."""
import json, random, sys, collections
random.seed(int(sys.argv[1]) if len(sys.argv) > 1 else 7); NPL = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
src = open('b12_plans.py').read().split("def draw():")[0]
exec(src)   # adj, actual, merged, connected (this also sets NPL and the seed from argv: reset below)
random.seed(int(sys.argv[1]) if len(sys.argv) > 1 else 7); NPL = int(sys.argv[2]) if len(sys.argv) > 2 else 2000
BURN = int(sys.argv[3]) if len(sys.argv) > 3 else 100000; THIN = int(sys.argv[4]) if len(sys.argv) > 4 else 2000
state = [list(g) for g in actual]; gid = {p: k for k, g in enumerate(state) for p in g}
def nother(p, gid_): return sum(1 for q in adj[p] if q in gid_ and gid_[q] != gid_[p])
plans, seen, acc, steps = [], set(), 0, 0
key = lambda st: tuple(sorted(tuple(sorted(g)) for g in st))
while len(plans) < NPL:
    steps += 1
    p = random.choice(merged); opts = [q for q in adj[p] if q in gid and gid[q] != gid[p]]
    if opts:
        q = random.choice(opts); gp, gq = gid[p], gid[q]
        Gp = [x for x in state[gp] if x != p] + [q]; Gq = [x for x in state[gq] if x != q] + [p]
        if connected(Gp) and connected(Gq):
            new = dict(gid); new[p], new[q] = gq, gp
            r = (1 / max(nother(p, new), 1) + 1 / max(nother(q, new), 1)) / (1 / max(nother(p, gid), 1) + 1 / max(nother(q, gid), 1))
            if random.random() < min(1.0, r): state[gp], state[gq] = Gp, Gq; gid = new; acc += 1
    if steps > BURN and steps % THIN == 0:
        plans.append(sorted(sorted(g) for g in state)); seen.add(key(state))
json.dump(dict(actual=actual, plans=plans, sampler='Metropolis-Hastings swap chain, uniform target', steps=steps, accept_rate=acc / steps,
               distinct=len(seen)), open('../results/plans_mcmc.json', 'w'))
share = sum(1 for pl in plans for g in pl if g in actual) / (len(plans) * len(actual))
print('plans', len(plans), 'distinct', len(seen), 'acceptance', round(acc / steps, 3), '| share of actual groups in sampled plans', round(share, 3))
