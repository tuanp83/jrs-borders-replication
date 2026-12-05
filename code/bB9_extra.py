"""Paper B (JRS version B), checks requested by the referee report of 05/12 (row-normalised estimator, bB1_norm.py).
  provq   : old-province x quarter effects removed instead of region x quarter effects (main sample, both periods)
  dark    : pseudo-border: internal links whose two cells both lie in the two darkest quintiles of pre-merger radiance form a type 'K'
  recov <seed> <reps>: recovery of log delta: panels simulated from the hQML estimates of both periods with delta_0 in {1, 0.67}
            (post-merger b_D = pre b_D / delta_0 relative to the retained change), same cells, links, quarters and demeaning; estimates by hQML.
Output ../results/B/extra_<check>[_s<seed>].json"""
import sys, os, json, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE); ck = sys.argv[1]; args = sys.argv[2:]
src = open('b10_checks.py').read(); sys.argv = ['b10_checks.py', 'none', '0.5', '0.0']
exec(src.split("qi = {q: k for k, q in enumerate(Q)}")[0])
from bB1_norm import make_fit_norm, log_delta
cells = cells_for([preS, postS]); out = dict(check=ck)
def both(fn, typer=std_typer, types=('D', 'R')):
    r = {}
    for est, het in (('hqml', True), ('qml', False)):
        f0 = fn(preS, cells, typer, list(types), hetero=het); f1 = fn(postS, cells, typer, list(types), hetero=het)
        r[est] = dict(pre=dict(rho=f0['rho'], **f0['b']), post=dict(rho=f1['rho'], **f1['b']), links=f0['links'], delta=float(np.exp(log_delta(f0, f1))))
    return r
if ck == 'provq':
    provs = sorted(set(old)); reg = np.array([provs.index(p) for p in old])   # 'within' reads the global reg
    with np.errstate(all='ignore'): out.update(both(make_fit_norm(n, L, Y, within, litv, detrend)))
elif ck == 'dark':
    thr = np.quantile(litv[cells], 0.4); dark = litv <= thr
    typer = lambda i, j, t, s: ('K' if (t == 'I' and dark[i] and dark[j]) else t)
    out.update(both(make_fit_norm(n, L, Y, within, litv, detrend), typer, ('K', 'D', 'R'))); out['dark_threshold'] = float(thr)
elif ck == 'recov':
    seed, reps = int(args[0]), int(args[1]); fn0 = make_fit_norm(n, L, Y, within, litv, detrend); rng = np.random.default_rng(seed); m = len(cells); res = {}
    par = {}
    for nm, T_ in (('pre', preS), ('post', postS)):
        f = fn0(T_, cells, std_typer, ['D', 'R'], hetero=True, return_parts=True); P = f['_parts']
        e = P['Yp'] - f['rho'] * (P['W_of'](np.array(f['x'][1:])) @ P['Yp']); par[nm] = dict(rho=f['rho'], b=f['b'], W_of=P['W_of'], grp=P['grp'], sd=np.array([e[P['grp'] == g].std() for g in range(5)]))
    for d0 in (1.0, 0.67):
        b1 = dict(R=par['pre']['b']['R'], D=par['pre']['b']['D'] / d0); draws = []
        for r in range(reps):
            Yb = Y.copy()
            for nm, T_, b in (('pre', preS, par['pre']['b']), ('post', postS, b1)):
                p_ = par[nm]; W = p_['W_of'](np.log([b['D'], b['R']])); lu = spl.splu((sp.identity(m, format='csc') - p_['rho'] * W).tocsc())
                E = rng.standard_normal((m, len(T_))) * p_['sd'][p_['grp']][:, None] + rng.standard_normal((m, 1)) * 0.5
                Yb[np.ix_(T_, cells)] = lu.solve(E).T
            fn = make_fit_norm(n, L, Yb, within, litv, detrend)
            g0 = fn(preS, cells, std_typer, ['D', 'R'], hetero=True); g1 = fn(postS, cells, std_typer, ['D', 'R'], hetero=True)
            draws.append([log_delta(g0, g1), g0['b']['D'], g0['b']['R'], g1['b']['D'], g1['b']['R'], g0['rho'], g1['rho']]); print(d0, r, round(draws[-1][0], 3), flush=True)
        res[str(d0)] = dict(true=dict(log_delta=float(np.log(d0)), pre=dict(rho=par['pre']['rho'], **par['pre']['b']), post=dict(rho=par['post']['rho'], **b1)), draws=draws)
    out['recov'] = res
json.dump(out, open(f'../results/B/extra_{ck}' + (f'_s{args[0]}' if ck == 'recov' else '') + '.json', 'w'), indent=1, default=float); print('saved', ck)
