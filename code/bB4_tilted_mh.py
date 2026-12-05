"""Paper B, direction B: multi-start Metropolis-Hastings sampler of feasible merger plans with a tilted target
    pi_lambda(plan) proportional to exp(lambda * links(plan))  on the feasible set (11 unchanged provinces fixed; the other 52 old provinces in
    connected groups with the actual sizes 17 x 2, 6 x 3), links(plan) = number of rook links between 0.05-degree cells of two old provinces
    placed in the same group (b17 definition). lambda = 0 is the uniform target. Move: swap two adjacent provinces in different groups (b21);
    Hastings ratio of b21 (proposal asymmetry) times exp(lambda * (links' - links)).
    Merge-split move (with probability 1/2): pick an adjacent pair of groups uniformly among the A(state) adjacent pairs, re-partition their
    union into two connected groups of the same two sizes, drawing the new pair with probability proportional to exp(lambda * links) over all
    such partitions (Gibbs step inside the union); accept with probability min(1, A(state)/A(state')). Both moves leave pi_lambda invariant.
Chains start from distinct greedy plans of b12 (dispersed start). Usage:
    python3 bB4_tilted_mh.py <chain id> <lambda> <n plans> <burn-in steps> <thinning> [seed]  -> ../results/B/mh_l<lambda>_c<chain>.json"""
import json, random, sys, os, collections
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
cid, lam, NPL, BURN, THIN = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
seed = int(sys.argv[6]) if len(sys.argv) > 6 else 1000 + cid
src = open('b12_plans.py').read().split("def draw():")[0]
_argv = sys.argv; sys.argv = ['b12_plans.py', '1', '1']; exec(src); sys.argv = _argv   # adj, actual, merged, connected
cid, lam, NPL, BURN, THIN = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])   # b12 overwrites NPL
random.seed(seed)
# link counts between old provinces (b17 definition, all cells)
exec(open('b17_plan_value.py').read().split("P = json.load(open('../results/plans.json'))")[0])   # cnt
pair = collections.defaultdict(int)
for (a, b), v in cnt.items(): pair[(a, b)] = v; pair[(b, a)] = v
def glinks(g): return sum(pair.get((x, y), 0) for i, x in enumerate(g) for y in g[i + 1:])
def links(st): return sum(glinks(g) for g in st)
P = json.load(open('../results/plans.json'))
state = [list(g) for g in P['plans'][(cid * 337) % len(P['plans'])]]   # dispersed starting plans
gid = {p: k for k, g in enumerate(state) for p in g}; cur = links(state)
def nother(p, gid_): return sum(1 for q in adj[p] if q in gid_ and gid_[q] != gid_[p])
plans, trace, acc, steps = [], [], 0, 0
import math
import itertools
def adj_pairs(st):
    g_ = {p: k for k, g in enumerate(st) for p in g}; ps = set()
    for p in merged:
        for q in adj[p]:
            if q in g_ and g_[q] != g_[p]: ps.add((min(g_[p], g_[q]), max(g_[p], g_[q])))
    return sorted(ps)
nacc_ms = 0
def merge_split():
    global state, gid, cur, nacc_ms
    AP = adj_pairs(state); a_, b_ = random.choice(AP); U = state[a_] + state[b_]; sa = len(state[a_])
    cands = []
    for c in itertools.combinations(sorted(U), sa):
        G1 = list(c); G2 = [x for x in U if x not in c]
        if connected(G1) and connected(G2): cands.append((G1, G2, glinks(G1) + glinks(G2)))
    base = glinks(state[a_]) + glinks(state[b_]); wts = [math.exp(lam * (v - base)) for _, _, v in cands]
    G1, G2, v = random.choices(cands, weights=wts)[0]
    new_state = [list(g) for g in state]; new_state[a_], new_state[b_] = G1, G2
    if random.random() < min(1.0, len(AP) / len(adj_pairs(new_state))):
        state = new_state; gid = {p: k for k, g in enumerate(state) for p in g}; cur += v - base; nacc_ms += 1
while len(plans) < NPL:
    steps += 1
    if random.random() < 0.5:
        merge_split()
        if steps > BURN and steps % THIN == 0: plans.append(sorted(sorted(g) for g in state)); trace.append(cur)
        continue
    p = random.choice(merged); opts = [q for q in adj[p] if q in gid and gid[q] != gid[p]]
    if opts:
        q = random.choice(opts); gp, gq = gid[p], gid[q]
        Gp = [x for x in state[gp] if x != p] + [q]; Gq = [x for x in state[gq] if x != q] + [p]
        if connected(Gp) and connected(Gq):
            new = dict(gid); new[p], new[q] = gq, gp
            dl = glinks(Gp) + glinks(Gq) - glinks(state[gp]) - glinks(state[gq])
            r = (1 / max(nother(p, new), 1) + 1 / max(nother(q, new), 1)) / (1 / max(nother(p, gid), 1) + 1 / max(nother(q, gid), 1))
            if random.random() < min(1.0, r * math.exp(lam * dl)):
                state[gp], state[gq] = Gp, Gq; gid = new; acc += 1; cur += dl
    if steps > BURN and steps % THIN == 0:
        plans.append(sorted(sorted(g) for g in state)); trace.append(cur)
os.makedirs('../results/B', exist_ok=True)
share = sum(1 for pl in plans for g in pl if g in actual) / (len(plans) * len(actual))
json.dump(dict(chain=cid, lam=lam, seed=seed, burn=BURN, thin=THIN, steps=steps, accept=acc / steps, accept_merge_split=nacc_ms / steps, actual=actual, actual_links=links([list(g) for g in actual]),
               plans=plans, links=trace, share_actual_groups=share), open(f'../results/B/mh_l{lam}_c{cid}.json', 'w'))
print(f'chain {cid} lambda {lam}: plans {len(plans)} mean links {sum(trace) / len(trace):.1f} (actual {links([list(g) for g in actual])}) '
      f'acceptance {acc / steps:.3f} share actual groups {share:.3f}', flush=True)
