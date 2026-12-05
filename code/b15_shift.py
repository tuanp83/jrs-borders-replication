"""Paper B (JORS), reviewer M7.3: does the sampling distribution of log delta_hat shift with delta, keeping its spread?
DGP on the balanced cell set and link structure of the main specification: y_q = (rho_I A_I + rho_D^t A_D + rho_R^t A_R)^(-1) e_q,
e_q ~ N(0, s^2 I), with the pre-reform QML estimates as parameters in both periods except rho_D^1 = rho_D^0 / delta_0 (removal of the border
multiplies the weight of dissolved links by 1/delta_0) and with the actual numbers of quarters (8 pre, 3 post). The type-level QML is
applied to each simulated panel. Output ../results/shift_<delta0>.json with the draws of log delta_hat.
Usage: python3 b15_shift.py <delta0> <R> <seed>"""
import sys, os, json, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
from scipy.optimize import minimize
d0, R, seed = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'b10_checks.py')).read()
sys.argv = ['b10_checks.py', 'none', '0.5', '0.0']
exec(src.split("qi = {q: k for k, q in enumerate(Q)}")[0])
cells = cells_for([preS, postS]); pos = -np.ones(n, int); pos[cells] = np.arange(len(cells)); m = len(cells)
Wt = {t: ([], [], []) for t in 'IDR'}
for i, j, t, s in L:
    if pos[i] < 0 or pos[j] < 0: continue
    r_, c2, v_ = Wt[t]; r_ += [pos[i], pos[j]]; c2 += [pos[j], pos[i]]; v_ += [1 / deg[i], 1 / deg[j]]
W = [sp.csc_matrix((v, (r, cc)), shape=(m, m)) for (r, cc, v) in (Wt[t] for t in 'IDR')]; I_ = sp.identity(m, format='csc')
th0, _, _ = fit(preS, cells, std_typer, 'IDR'); rho0 = np.array([th0[k] for k in 'IDR']); rho1 = rho0.copy(); rho1[1] = rho0[1] / d0
def est(Yp):
    WY = [w @ Yp for w in W]; Te = Yp.shape[1]
    def nll(th):
        A = I_ - sum(a * w for a, w in zip(th, W))
        try: lu = spl.splu(A)
        except Exception: return 1e12
        e = Yp - sum(a * wy for a, wy in zip(th, WY)); return -(Te * np.sum(np.log(np.abs(lu.U.diagonal()))) - 0.5 * m * Te * np.log((e * e).sum() / (m * Te)))
    return minimize(nll, np.array([0.5, 0.3, 0.3]), method='Nelder-Mead', options=dict(xatol=1e-5, fatol=1e-4, maxiter=4000)).x
rng = np.random.default_rng(seed); lu0 = spl.splu(I_ - sum(a * w for a, w in zip(rho0, W))); lu1 = spl.splu(I_ - sum(a * w for a, w in zip(rho1, W))); out = []
for b in range(R):
    Y0 = np.column_stack([lu0.solve(rng.standard_normal(m)) for _ in range(8)]); Y1 = np.column_stack([lu1.solve(rng.standard_normal(m)) for _ in range(3)])
    Y0 -= Y0.mean(1, keepdims=True); Y1 -= Y1.mean(1, keepdims=True)
    a, c = est(Y0), est(Y1); bD0, bR0, bD1, bR1 = a[1] / a[0], a[2] / a[0], c[1] / c[0], c[2] / c[0]
    out.append(float(np.log(bD0 / bD1) - np.log(bR0 / bR1)) if min(bD0, bR0, bD1, bR1) > 0 else None); print(b, out[-1], flush=True)
json.dump(dict(delta0=d0, R=R, seed=seed, rho_pre=rho0.tolist(), rho_post=rho1.tolist(), log_delta=out), open(f'../results/shift_{d0}_s{seed}.json', 'w'))
