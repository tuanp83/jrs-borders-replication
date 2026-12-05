"""Paper B (JRS version B), H3: pseudo-true type-level weights when the outcome is the sum of a component that follows model (5)
and a component whose dependence does not involve provincial borders.
Sigma_y = Sigma_x(rho, b, Omega) + c Sigma_u, with c set so that tr(c Sigma_u) / tr(Sigma_y) = share. Designs for Sigma_u:
  'white'  : independent across cells, variance proportional to Omega;
  'smooth' : the same SAR process with all weights equal to one (b_D = b_R = 1).
The pseudo-true (rho, b_D, b_R, sigma_g^2) minimise the expected concentrated hQML criterion
  Q(beta) = 0.5 sum_g n_g log( mean_{i in g} [S Sigma_y S']_ii ) - log|S|,  S = I - rho W(b).
Scenarios: 'pre'  true (b_D, b_R) = pre-merger estimates;  'post' true b_D = 1 (dissolved border weight equal to an internal link), b_R as before.
Output ../results/B/attenuation.json"""
import sys, os, json, types as _t, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
from scipy.optimize import minimize as _min
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
src = open('b10_checks.py').read(); sys.argv = ['b10_checks.py', 'none', '0.5', '0.0']
exec(src.split("qi = {q: k for k, q in enumerate(Q)}")[0])
import bB1_norm
bB1_norm.minimize = lambda f, x0, **k: _t.SimpleNamespace(x=np.array(x0, float), fun=f(np.array(x0, float)), success=True)
fit_norm = bB1_norm.make_fit_norm(n, L, Y, within, litv, detrend); cells = cells_for([preS, postS])
M = json.load(open('../results/B/main_norm.json'))['hqml']; actual = json.load(open('../results/plans.json'))['actual']
gid = {p: k for k, g in enumerate(actual) for p in g}; segs = {l[3] for l in L if l[3] is not None}
Dset = {s for s in segs if s[0] in gid and s[1] in gid and gid[s[0]] == gid[s[1]]}
typer = lambda i, j, t, s: t if t == 'I' else ('D' if s in Dset else 'R')
x0 = np.array(M['pre']['x']); f = fit_norm(preS, cells, typer, ['D', 'R'], hetero=True, start=x0, return_parts=True); P = f['_parts']
W_of, grp, G_, Yp, m = P['W_of'], P['grp'], P['ngroups'], P['Yp'], len(cells); I_ = sp.identity(m, format='csc'); sel = [grp == g for g in range(G_)]
rho0 = np.tanh(x0[0]); e = Yp - rho0 * (W_of(x0[1:]) @ Yp); om = np.array([(e[sel[g]] ** 2).mean() for g in range(G_)])[grp]   # Omega (per cell), scale irrelevant
def Sig(rho, lb):
    Si = np.linalg.inv((I_ - rho * W_of(lb)).toarray()); return (Si * om) @ Si.T
def pseudo(Sy, start):
    def Q(th):
        rho = np.tanh(th[0]); S = (I_ - rho * W_of(th[1:])).tocsr()
        try: lu = spl.splu(S.tocsc())
        except Exception: return 1e12
        d = np.asarray(S.multiply(S @ Sy).sum(axis=1)).ravel()
        return 0.5 * sum(sel[g].sum() * np.log(d[sel[g]].mean()) for g in range(G_)) - np.sum(np.log(np.abs(lu.U.diagonal())))
    r = _min(Q, start, method='Nelder-Mead', options=dict(xatol=1e-5, fatol=1e-7, maxiter=3000)); return r.x
res = []
Su = dict(white=np.diag(om), smooth=Sig(rho0, np.zeros(2)))
for scen, lb in (('pre', x0[1:]), ('post', np.array([0.0, x0[2]]))):
    Sx = Sig(rho0, lb); tx = np.trace(Sx); truth = np.r_[x0[0], lb]
    z = pseudo(Sx, truth + np.array([0.05, 0.1, -0.1])); print(scen, 'check share 0:', np.tanh(z[0]), np.exp(z[1:]), 'true', rho0, np.exp(lb), flush=True)
    res.append(dict(scenario=scen, design='none', share=0.0, rho=float(np.tanh(z[0])), bD=float(np.exp(z[1])), bR=float(np.exp(z[2])), true_bD=float(np.exp(lb[0])), true_bR=float(np.exp(lb[1]))))
    for des in ('white', 'smooth'):
        for share in (0.1, 0.25, 0.5):
            c = share / (1 - share) * tx / np.trace(Su[des]); z = pseudo(Sx + c * Su[des], truth)
            res.append(dict(scenario=scen, design=des, share=share, rho=float(np.tanh(z[0])), bD=float(np.exp(z[1])), bR=float(np.exp(z[2])), true_bD=float(np.exp(lb[0])), true_bR=float(np.exp(lb[1]))))
            print(res[-1], flush=True)
json.dump(dict(rho_true=float(rho0), results=res), open('../results/B/attenuation.json', 'w'))
