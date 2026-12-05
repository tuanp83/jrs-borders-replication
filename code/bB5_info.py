"""Paper B, direction B: local identification of the row-normalised model at the estimates (Rothenberg 1971: under regularity,
theta_0 is locally identified iff the information matrix is nonsingular at theta_0).
Model in one period, quarter q: y_q = S^{-1} e_q, S = I - rho W(b), e_q ~ N(0, Omega), Omega = diag(sigma^2_{g(i)}) (5 radiance groups).
Parameters theta = (rho, log b_D, log b_R, sigma^2_1..sigma^2_5). With H_psi = S_psi S^{-1} (S_psi = dS/dpsi):
  I_{psi,phi} = Teff [tr(H_psi H_phi) + tr(Omega^{-1} H_psi Omega H_phi')],  I_{psi,g} = -Teff tr(D_g H_psi) / sigma_g^2,
  I_{g,g'} = Teff 1{g=g'} n_g / (2 sigma_g^4),  Teff = T - 1 (within transformation).
Reported per period: eigenvalues and condition number of the Schur complement for (rho, log b_D, log b_R) after the variance block,
the implied s.e., and the Hessian s.e. of bB2 for comparison. Also a profile log-likelihood in log b_D (others re-optimised) on a grid.
Usage: python3 bB5_info.py -> ../results/B/info.json"""
import sys, os, json, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
from scipy.optimize import minimize
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
src = open('b10_checks.py').read(); sys.argv = ['b10_checks.py', 'none', '0.5', '0.0']
exec(src.split("qi = {q: k for k, q in enumerate(Q)}")[0])
from bB1_norm import make_fit_norm
fit_norm = make_fit_norm(n, L, Y, within, litv, detrend)
cells = cells_for([preS, postS]); M = json.load(open('../results/B/main_norm.json')); out = {}
for lab, T in (('pre', preS), ('post', postS)):
    f = fit_norm(T, cells, std_typer, ['D', 'R'], hetero=True, start=np.array(M['hqml'][lab]['x']), return_parts=True); P = f['_parts']
    W_of, Yp, grp, Teff = P['W_of'], P['Yp'], P['grp'], P['Teff']; m = Yp.shape[0]
    rho = f['rho']; lb = np.array(f['x'][1:]); W = W_of(lb); S = (sp.identity(m, format='csc') - rho * W).tocsc()
    e = S @ Yp; sig2 = np.array([(e[grp == g] ** 2).mean() for g in range(5)]); om = sig2[grp]
    Sinv = spl.splu(S).solve(np.eye(m))
    h = 1e-5; dW = [(W_of(lb + h * np.eye(2)[k]) - W_of(lb - h * np.eye(2)[k])) / (2 * h) for k in range(2)]
    Spsi = [-W, -rho * dW[0], -rho * dW[1]]                  # dS/drho, dS/dlog bD, dS/dlog bR
    Hm = [np.asarray(s_ @ Sinv) for s_ in Spsi]
    k3 = 3; I = np.zeros((k3 + 5, k3 + 5)); ratio = om[None, :] / om[:, None]
    for a in range(k3):
        for b in range(a, k3):
            v = np.sum(Hm[a] * Hm[b].T) + np.sum(Hm[a] * Hm[b] * ratio); I[a, b] = I[b, a] = Teff * v
        dg = np.diag(Hm[a])
        for g in range(5): I[a, k3 + g] = I[k3 + g, a] = -Teff * dg[grp == g].sum() / sig2[g]
    for g in range(5): I[k3 + g, k3 + g] = Teff * (grp == g).sum() / (2 * sig2[g] ** 2)
    A, B, C = I[:k3, :k3], I[:k3, k3:], I[k3:, k3:]; Sch = A - B @ np.linalg.solve(C, B.T)
    ev = np.linalg.eigvalsh(Sch); se = np.sqrt(np.diag(np.linalg.inv(Sch)))
    # profile log-likelihood in log b_D
    grid = np.log(np.linspace(0.3, 1.6, 27)); prof = []
    for v in grid:
        g_ = lambda th: P['nll'](np.r_[th[0], v, th[1]])
        r = minimize(g_, np.r_[f['x'][0], f['x'][2]], method='Nelder-Mead', options=dict(xatol=1e-5, fatol=1e-5)); prof.append(float(-r.fun))
    prof = np.array(prof); locmax = [float(np.exp(grid[i])) for i in range(1, len(grid) - 1) if prof[i] > prof[i - 1] and prof[i] > prof[i + 1]]
    out[lab] = dict(eig_schur=ev.tolist(), cond_schur=float(ev.max() / ev.min()), se_info=se.tolist(), se_hessian=M['hqml'][lab]['se_x'],
                    sigma2=sig2.tolist(), profile_bD_grid=np.exp(grid).tolist(), profile_loglik=(prof - prof.max()).tolist(), profile_local_maxima_bD=locmax,
                    estimate=dict(rho=rho, bD=f['b']['D'], bR=f['b']['R']))
    print(lab, 'Schur eig', ev.round(1), 'cond %.1f' % (ev.max() / ev.min()), 'se_info', se.round(4), 'se_hess', np.round(M['hqml'][lab]['se_x'][:], 4)[[0, 1, 2]] if len(M['hqml'][lab]['se_x']) else '', 'profile maxima bD', locmax, flush=True)
    del Sinv, Hm
json.dump(out, open('../results/B/info.json', 'w'), indent=1)
