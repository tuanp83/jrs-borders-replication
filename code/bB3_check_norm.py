"""Paper B, direction B: checks of the row-normalised estimator.
(1) Recovery: simulate y_q = rho W(b) y_q + e_q on the actual estimation cells and links (pre-period structure: T = len(preS) quarters),
    heteroskedastic errors by radiance quintile (sd from the hQML fit), cell + region x quarter effects removed as in the data;
    true (rho, bD, bR) in {(0.77, 0.67, 0.69), (0.77, 1.0, 1.0), (0.77, 0.5, 1.0)}; 20 replications each.
(2) Decomposition of the difference with the pooled estimator: pooled model with A normalised inside the sample (instead of the full grid).
Usage: python3 bB3_check_norm.py -> ../results/B/check_norm.json"""
import sys, os, json, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
src = open('b10_checks.py').read(); sys.argv = ['b10_checks.py', 'none', '0.5', '0.0']
exec(src.split("qi = {q: k for k, q in enumerate(Q)}")[0])
from bB1_norm import make_fit_norm
fit_norm = make_fit_norm(n, L, Y, within, litv, detrend)
cells = cells_for([preS, postS]); out = {}
# (1) recovery
f = fit_norm(preS, cells, std_typer, ['D', 'R'], hetero=True, return_parts=True); P = f['_parts']; W_of, grp, m = P['W_of'], P['grp'], len(cells)
e_hat = P['Yp'] - f['rho'] * (W_of(np.array(f['x'][1:])) @ P['Yp']); sdg = np.array([e_hat[grp == g].std() for g in range(5)])
Tn = len(preS); rng = np.random.default_rng(5); rec = {}
Yfake_full = np.full((Tn, n), np.nan)
for (rho, bD, bR) in ((0.77, 0.67, 0.69), (0.77, 1.0, 1.0), (0.77, 0.5, 1.0)):
    W = W_of(np.log([bD, bR])); lu = spl.splu((sp.identity(m, format='csc') - rho * W).tocsc()); est = []
    for r in range(20):
        E = rng.standard_normal((m, Tn)) * sdg[grp][:, None] + rng.standard_normal((m, 1)) * 0.5   # plus a cell effect
        Ysim = lu.solve(E)
        Yb = Y.copy(); Yb[np.ix_(preS, cells)] = Ysim.T
        fn = make_fit_norm(n, L, Yb, within, litv, detrend)
        g_ = fn(preS, cells, std_typer, ['D', 'R'], hetero=True); est.append([g_['rho'], g_['b']['D'], g_['b']['R']])
    est = np.array(est); rec[f'{rho}_{bD}_{bR}'] = dict(mean=est.mean(0).tolist(), sd=est.std(0).tolist())
    print('true', (rho, bD, bR), 'mean', est.mean(0).round(3), 'sd', est.std(0).round(3), flush=True)
out['recovery'] = rec
# (2) pooled with in-sample normalisation
pos = -np.ones(n, int); pos[cells] = np.arange(len(cells)); degS = np.zeros(n)
for i, j, t, s in L:
    if pos[i] >= 0 and pos[j] >= 0: degS[i] += 1; degS[j] += 1
deg_full = deg.copy(); res = {}
for lab, dd in (('full_grid', deg_full), ('in_sample', degS)):
    deg[:] = dd; r0 = fit(preS, cells, std_typer, 'IDR')[0]; r1 = fit(postS, cells, std_typer, 'IDR')[0]; d = delta_from(r0, r1)
    res[lab] = dict(pre=r0, post=r1, **d); print('pooled', lab, {k: round(v, 3) for k, v in d.items() if v is not None}, flush=True)
deg[:] = deg_full; out['pooled_normalisation'] = res
json.dump(out, open('../results/B/check_norm.json', 'w'), indent=1, default=float)
