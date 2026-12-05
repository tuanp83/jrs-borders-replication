"""Paper B, direction B: row-normalised (structural) estimator of equation (1) of the paper.
Within a period: y_q = rho W(b) y_q + e_q, with [W(b)]_ij = a_ij w_ij / sum_l a_il w_il, a = rook contiguity among the cells of the
estimation sample (row normalisation inside the sample), w_ij = 1 for internal links and w_ij = b_k for a link of non-internal type k.
Parameters (rho, log b_k), rho = tanh(r) in (-1, 1). Cell and region x quarter effects removed within the period (as in b5/b10), (T-1) correction.
hetero=True: error variances specific to quintiles of pre-reform radiance (concentrated out) = hQML; hetero=False: one variance (QML).
Exposes fit_norm(T, cells, typer, types) -> dict(rho=..., b={k: ...}, nll=..., m=...).  Imported via exec of b10_checks.py's data part."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
from scipy.optimize import minimize


def make_fit_norm(n, L, Y, within, litv, detrend=None):
    _cache = {}

    def fit_norm(T, cells, typer, types, hetero=True, ngroups=5, trend=False, start=None, return_parts=False):
        """types: non-internal link types (e.g. ['D', 'R']); typer(i, j, t, s) returns 'I', a type in types, or None (link dropped)."""
        pos = -np.ones(n, int); pos[cells] = np.arange(len(cells)); m = len(cells)
        li, lj, lk = [], [], []
        kidx = {k: a + 1 for a, k in enumerate(types)}
        for i, j, t, s in L:
            if pos[i] < 0 or pos[j] < 0: continue
            k = typer(i, j, t, s)
            if k is None: continue
            li.append(pos[i]); lj.append(pos[j]); lk.append(0 if k == 'I' else kidx[k])
        li, lj, lk = map(np.array, (li, lj, lk))
        rows = np.r_[li, lj]; colz = np.r_[lj, li]; kk = np.r_[lk, lk]
        key = (tuple(T), trend)
        if key not in _cache:
            with np.errstate(all='ignore'):
                Dp = within(Y[T])
            if trend: Dp = detrend(Dp)
            _cache[key] = Dp
        Yp = _cache[key][:, cells].T
        Teff = len(T) - 1 - int(trend); I_ = sp.identity(m, format='csc')
        lv = litv[cells]; edges = np.quantile(lv, np.linspace(0, 1, ngroups + 1)[1:-1]); grp = np.searchsorted(edges, lv, side='right')
        if not hetero: grp = np.zeros(m, int); ngroups = 1
        sel = [grp == g for g in range(ngroups)]

        def W_of(lb):
            w = np.r_[1.0, np.exp(lb)][kk]
            rs = np.bincount(rows, weights=w, minlength=m)
            return sp.csc_matrix((w / rs[rows], (rows, colz)), shape=(m, m))

        def nll(th):
            rho = np.tanh(th[0]); W = W_of(th[1:])
            try: lu = spl.splu((I_ - rho * W).tocsc())
            except Exception: return 1e12
            e = Yp - rho * (W @ Yp); ss = 0.0
            for g in range(ngroups):
                mg = sel[g].sum(); ss += 0.5 * mg * Teff * np.log((e[sel[g]] ** 2).sum() / (mg * Teff))
            return -(Teff * np.sum(np.log(np.abs(lu.U.diagonal()))) - ss)

        x0 = np.r_[np.arctanh(0.8), np.zeros(len(types))] if start is None else start
        r = minimize(nll, x0, method='Nelder-Mead', options=dict(xatol=1e-5, fatol=1e-5, maxiter=6000))
        out = dict(rho=float(np.tanh(r.x[0])), b={k: float(np.exp(r.x[1 + a])) for a, k in enumerate(types)}, nll=float(r.fun), m=m,
                   x=r.x.tolist(), converged=bool(r.success), links={('I' if k == 0 else types[k - 1]): int((lk == k).sum()) for k in range(len(types) + 1)})
        if return_parts: out['_parts'] = dict(W_of=W_of, Yp=Yp, grp=grp, ngroups=ngroups, Teff=Teff, nll=nll)
        return out

    return fit_norm


def log_delta(f0, f1):
    """delta = omega^0 / omega^1 convention: log delta = log(bD0/bD1) - log(bR0/bR1)."""
    return float(np.log(f0['b']['D'] / f1['b']['D']) - np.log(f0['b']['R'] / f1['b']['R']))
