"""Paper B (JRS version B), H5: plan distribution of the post-merger log weight ratio with two post-merger quarters (2026Q1, 2026Q2)
instead of three, for the 2,000 plans of the tilted chains (hQML, same cells). Compared with the stored three-quarter values, this
shows how the variance over plans depends on the number of post-merger quarters.
Usage: python3 bB12_post2.py <first> <last>  -> ../results/B/post2_<first>_<last>.json"""
import sys, os, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); a0, a1 = int(sys.argv[1]), int(sys.argv[2])
src = open('b10_checks.py').read(); sys.argv = ['b10_checks.py', 'none', '0.5', '0.0']
exec(src.split("qi = {q: k for k, q in enumerate(Q)}")[0])
from bB1_norm import make_fit_norm
qi = {q: k for k, q in enumerate(Q)}; fit_norm = make_fit_norm(n, L, Y, within, litv, detrend); cells = cells_for([preS, postS])
T2 = [qi['2026Q1'], qi['2026Q2']]; M = json.load(open('../results/B/main_norm.json'))['hqml']
plans = []
for c in range(5): plans += json.load(open(f'../results/B/mh_l0.06_c{c}.json'))['plans']
actual = json.load(open('../results/plans.json'))['actual']; segs = {l[3] for l in L if l[3] is not None}; res = []
for pl in ([actual] if a0 < 0 else plans[a0:a1]):
    gid = {p: k for k, g in enumerate(pl) for p in g}; Dset = {s for s in segs if s[0] in gid and s[1] in gid and gid[s[0]] == gid[s[1]]}
    typer = lambda i, j, t, s: t if t == 'I' else ('D' if s in Dset else 'R')
    f = fit_norm(T2, cells, typer, ['D', 'R'], hetero=True, start=np.array(M['post']['x'])); res.append(dict(D=f['b']['D'], R=f['b']['R'], rho=f['rho']))
json.dump(dict(first=a0, last=a1, quarters=['2026Q1', '2026Q2'], draws=res), open(f'../results/B/post2_{a0}_{a1}.json', 'w')); print('saved', a0, a1)
