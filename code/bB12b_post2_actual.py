"""Paper B, H5: Hessian-based variance of log(b_D/b_R) for the actual plan with two post-merger quarters (2026Q1, 2026Q2)."""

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
def hess(f, x, h=1e-3):
    k = len(x); H = np.zeros((k, k))
    for a in range(k):
        for b in range(k):
            ea, eb = np.eye(k)[a] * h, np.eye(k)[b] * h
            H[a, b] = (f(x + ea + eb) - f(x + ea - eb) - f(x - ea + eb) + f(x - ea - eb)) / (4 * h * h)
    return H


out = dict(pre=[Q[i] for i in preS], post=[Q[i] for i in postS], cells=int(len(cells)))
pl = actual; gid = {p: k for k, g in enumerate(pl) for p in g}; Dset = {s for s in segs if s[0] in gid and s[1] in gid and gid[s[0]] == gid[s[1]]}
typer = lambda i, j, t, s: t if t == 'I' else ('D' if s in Dset else 'R')
f = fit_norm(T2, cells, typer, ['D', 'R'], hetero=True, start=np.array(M['post']['x']), return_parts=True)
x = np.array(f['x']); V = np.linalg.inv(hess(f['_parts']['nll'], x)); g = np.array([0, 1, -1])
out = dict(quarters=['2026Q1', '2026Q2'], rho=f['rho'], b=f['b'], x=x.tolist(), V_x=V.tolist(), var_log_ratio=float(g @ V @ g))
json.dump(out, open('../results/B/post2_actual_hessian.json', 'w')); print(out['b'], out['var_log_ratio'])
