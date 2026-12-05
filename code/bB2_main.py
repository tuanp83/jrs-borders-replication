"""Paper B, direction B: main estimate with the row-normalised estimator (bB1_norm.py) on the actual plan, hQML (main) and QML,
plus numerical-Hessian standard errors of (rho, log b_D, log b_R) by period and delta-method s.e. of log delta (descriptive).
Usage: python3 bB2_main.py  -> ../results/B/main_norm.json"""
import sys, os, json, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
src = open('b10_checks.py').read(); sys.argv = ['b10_checks.py', 'none', '0.5', '0.0']
exec(src.split("qi = {q: k for k, q in enumerate(Q)}")[0])
from bB1_norm import make_fit_norm, log_delta
fit_norm = make_fit_norm(n, L, Y, within, litv, detrend)
cells = cells_for([preS, postS])


def hess(f, x, h=1e-3):
    k = len(x); H = np.zeros((k, k))
    for a in range(k):
        for b in range(k):
            ea, eb = np.eye(k)[a] * h, np.eye(k)[b] * h
            H[a, b] = (f(x + ea + eb) - f(x + ea - eb) - f(x - ea + eb) + f(x - ea - eb)) / (4 * h * h)
    return H


out = dict(pre=[Q[i] for i in preS], post=[Q[i] for i in postS], cells=int(len(cells)))
for est, het in (('hqml', True), ('qml', False)):
    t0 = time.time(); res = {}
    for lab, T in (('pre', preS), ('post', postS)):
        f = fit_norm(T, cells, std_typer, ['D', 'R'], hetero=het, return_parts=True)
        x = np.array(f['x']); V = np.linalg.inv(hess(f['_parts']['nll'], x)); f.pop('_parts')
        f['V_x'] = V.tolist(); f['se_x'] = np.sqrt(np.diag(V)).tolist(); res[lab] = f
    ld = log_delta(res['pre'], res['post'])
    g = np.array([0, 1, -1]); var = g @ np.array(res['pre']['V_x']) @ g + g @ np.array(res['post']['V_x']) @ g
    res.update(log_delta=ld, delta=float(np.exp(ld)), log_delta_se_hessian=float(np.sqrt(var)), seconds=time.time() - t0)
    out[est] = res
    print(est, 'pre rho %.3f bD %.3f bR %.3f | post rho %.3f bD %.3f bR %.3f | delta %.3f (se log %.3f) | %.0fs' % (
        res['pre']['rho'], res['pre']['b']['D'], res['pre']['b']['R'], res['post']['rho'], res['post']['b']['D'], res['post']['b']['R'],
        res['delta'], res['log_delta_se_hessian'], res['seconds']), flush=True)
os.makedirs('../results/B', exist_ok=True)
json.dump(out, open('../results/B/main_norm.json', 'w'), indent=1)
