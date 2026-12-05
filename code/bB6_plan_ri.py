"""Paper B, direction B: feasible-plan randomisation inference with the row-normalised estimator (bB1_norm.py).
For each plan, cross-border links are relabelled (D: both old provinces in one group of the plan; R: otherwise), and the estimator is re-run
in both periods (start values: the actual-plan estimates). Statistic: log delta = log(bD0/bD1) - log(bR0/bR1).
Plans: SRC = 'mh006' (pooled chains of bB4 with lambda 0.06), 'mh0' (lambda 0), 'greedy' (b12 plans.json), or 'actual'.
Usage: python3 bB6_plan_ri.py <SRC> <first> <last, exclusive> [hqml|qml]  -> ../results/B/ri_<SRC>_<est>_<first>_<last>.json"""
import sys, os, json, glob, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
SRC, a0, a1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); EST = sys.argv[4] if len(sys.argv) > 4 else 'hqml'
src = open('b10_checks.py').read(); sys.argv = ['b10_checks.py', 'none', '0.5', '0.0']
exec(src.split("qi = {q: k for k, q in enumerate(Q)}")[0])
from bB1_norm import make_fit_norm, log_delta
fit_norm = make_fit_norm(n, L, Y, within, litv, detrend)
cells = cells_for([preS, postS]); M = json.load(open('../results/B/main_norm.json'))[EST]; het = EST == 'hqml'


def load_plans(src_):
    if src_ == 'greedy': return json.load(open('../results/plans.json'))['plans']
    lam = {'mh006': '0.06', 'mh0': '0'}[src_]; out = []
    for c in range(5): out += json.load(open(f'../results/B/mh_l{lam}_c{c}.json'))['plans']
    return out


actual = json.load(open('../results/plans.json'))['actual']
plans = [actual] if SRC == 'actual' else load_plans(SRC)[a0:a1]
segs = {l[3] for l in L if l[3] is not None}; res = []; t0 = time.time()
for pl in plans:
    gid = {p: k for k, g in enumerate(pl) for p in g}
    Dset = {s for s in segs if s[0] in gid and s[1] in gid and gid[s[0]] == gid[s[1]]}
    typer = lambda i, j, t, s: t if t == 'I' else ('D' if s in Dset else 'R')
    f0 = fit_norm(preS, cells, typer, ['D', 'R'], hetero=het, start=np.array(M['pre']['x']))
    f1 = fit_norm(postS, cells, typer, ['D', 'R'], hetero=het, start=np.array(M['post']['x']))
    res.append(dict(log_delta=log_delta(f0, f1), pre=dict(rho=f0['rho'], **f0['b']), post=dict(rho=f1['rho'], **f1['b']), n_D_segments=len(Dset)))
fn = f'../results/B/ri_{SRC}_{EST}_{a0}_{a1}.json'
json.dump(dict(src=SRC, est=EST, first=a0, last=a1, draws=res, seconds=time.time() - t0), open(fn, 'w'))
print('saved', fn, f'{time.time() - t0:.0f}s', flush=True)
