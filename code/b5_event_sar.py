"""Paper B: (1) quarterly event study with segment-cluster bootstrap bands; (2) structural spatial-autoregressive estimate of the border factor.
Data and preprocessing as in b4_comove.py (Quality-0 pixels, log(rad + c), quarterly means, cell + region x quarter effects removed).

(1) Event study. For each cross-border link and quarter: product of the standardised demeaned values of the two cells. Segment-level quarterly
    means; statistic(q) = weighted mean over dissolved segments - weighted mean over retained segments, normalised to the pre-period mean.
    95% bands: segment-cluster bootstrap (dissolved and retained segments resampled separately, 2,000 draws). Joint pre-trend test: Wald
    statistic on the pre-period coefficients (bootstrap covariance), chi-square with (#pre - 1) d.o.f.

(2) Structural SAR, estimated separately for the pre and post periods on the balanced set of cells (complete in every quarter of the period):
        y_t = (rho_I W_I + rho_D W_D + rho_R W_R) y_t + e_t,   t = quarters of the period,
    with cell and region x quarter effects removed within each period, and where W = rook contiguity, row-standardised on the full grid, and W_I, W_D, W_R keep the links of each type (internal, dissolved, retained),
    so the three rho's are per-link strengths on a common scale. QML with the Lee-Yu (T-1) correction for the cell effects; log-determinant by
    sparse LU. Border factor in period p: b_D(p) = rho_D(p)/rho_I(p), b_R(p) = rho_R(p)/rho_I(p) (1 = no border penalty).
    Reform effect: delta = [b_D(post)/b_D(pre)] / [b_R(post)/b_R(pre)]; if the border penalty is removed for dissolved links, delta > 1.
    Inference: segment-cluster bootstrap is too costly for the full QML, so (a) delta-method standard errors from the numerical Hessian and
    (b) a cheap check: 'retained' as a placebo split (random half of retained segments relabelled), 200 draws, gives a placebo distribution.
Usage: python3 b5_event_sar.py [c] [lit_threshold] [n_placebo] [min quarter coverage for the SAR, default 0.8]  -> ../results/event_sar_c<c>_lit<thr>.json and ../results/fig_event_c<c>_lit<thr>.pdf"""
import sys, os, json, datetime as dt, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
from scipy.optimize import minimize
from prov_codes import ORDER, OLD2NEW
c = float(sys.argv[1]) if len(sys.argv) > 1 else 0.5; thr = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
NPL = int(sys.argv[3]) if len(sys.argv) > 3 else 100; COVMIN = float(sys.argv[4]) if len(sys.argv) > 4 else 0.8
PANEL = os.environ.get('PANEL', '../data/VIIRS_BlackMarble/grid005/panel.npz'); TAG = os.environ.get('TAG', ''); LEVEL = os.environ.get('TRANSFORM', 'log') == 'level'
Z = np.load(os.path.expanduser(PANEL), allow_pickle=True)   # PANEL/TAG/TRANSFORM=level let the same code run on the NO2 panel (b7_no2_grid.py)
rad = Z['rad_q0']; shr = Z['share_q0']; months = [str(m) for m in Z['months']]; prod = [str(p) for p in Z['prod']]
def ym(d7): d = dt.date(int(d7[:4]), 1, 1) + dt.timedelta(int(d7[4:]) - 1); return d.year, d.month
def month_end(y, m): return dt.date(y + (m == 12), m % 12 + 1, 1) - dt.timedelta(1)
keep = [bool(pr) and (dt.date(int(pr[:4]), 1, 1) + dt.timedelta(int(pr[4:]) - 1)) > month_end(*ym(mo)) for mo, pr in zip(months, prod)]
qlab = [f'{y}Q{(m - 1) // 3 + 1}' for y, m in map(ym, months)]
Q = sorted(set(q for q, k in zip(qlab, keep) if k and sum(kk and qq == q for qq, kk in zip(qlab, keep)) >= 2)); nQ = len(Q); n = rad.shape[1]  # quarters with >= 2 complete months
Y = np.full((nQ, n), np.nan)
for k, q in enumerate(Q):
    ts = [t for t in range(len(months)) if qlab[t] == q and keep[t]]
    v = (rad[ts].astype(float) if LEVEL else np.log(rad[ts] + c)); v[shr[ts] < 0.3] = np.nan; cnt = np.isfinite(v).sum(0)
    with np.errstate(all='ignore'): Y[k] = np.where(cnt >= 2, np.nanmean(v, 0), np.nan)
sizes = [11, 14, 14, 5, 6, 13]; reg_of = {}; k0 = 0
for r, s_ in enumerate(sizes):
    for p in ORDER[k0:k0 + s_]: reg_of[p] = r
    k0 += s_
old = Z['old']; new = Z['new']; reg = np.array([reg_of.get(p, 6) for p in old])   # region 6 = cells outside Vietnam (border panel of b11)
def within(Yin):
    D = Yin.copy(); M = np.isfinite(D)
    for _ in range(50):
        D = D - np.nanmean(D, 0)[None, :]
        for r in np.unique(reg):
            s = reg == r; D[:, s] = D[:, s] - np.nanmean(D[:, s], 1)[:, None]
    D[~M] = np.nan; return D
with np.errstate(all='ignore'): D = within(Y)
pre = [i for i, q in enumerate(Q) if q <= '2025Q1']; post = [i for i, q in enumerate(Q) if q >= '2025Q3']
litv = np.nanmean(rad[[t for t in range(len(months)) if keep[t] and qlab[t] <= '2025Q1']], 0)
rows = Z['grid_rows']; cols = Z['grid_cols']; idx = {(a, b): i for i, (a, b) in enumerate(zip(rows, cols))}
L = []
for i, (a, b) in enumerate(zip(rows, cols)):
    for da, db in ((0, 1), (1, 0)):
        j = idx.get((a + da, b + db))
        if j is None: continue
        if old[i] == old[j]: L.append((i, j, 'I', None))
        elif new[i] == new[j]: L.append((i, j, 'D', tuple(sorted((old[i], old[j])))))
        else: L.append((i, j, 'R', tuple(sorted((old[i], old[j])))))
out = dict(c=c, lit_threshold=thr, quarters=Q, pre=[Q[i] for i in pre], post=[Q[i] for i in post], months_used=int(sum(keep)))
rng = np.random.default_rng(7)

# ---------------- (1) event study ----------------
Lx = [l for l in L if l[2] != 'I' and litv[l[0]] > thr and litv[l[1]] > thr]
segs = sorted({l[3] for l in Lx}); sid = {s: k for k, s in enumerate(segs)}; isD = np.array([OLD2NEW[s[0]] == OLD2NEW[s[1]] for s in segs])
sd = np.nanstd(D, 0); S = np.zeros((len(segs), nQ)); C = np.zeros((len(segs), nQ))
for i, j, t, s in Lx:
    x = D[:, i] * D[:, j] / (sd[i] * sd[j]); m = np.isfinite(x); S[sid[s], m] += x[m]; C[sid[s], m] += 1
def es(a, b):
    with np.errstate(all='ignore'):
        e = S[a].sum(0) / C[a].sum(0) - S[b].sum(0) / C[b].sum(0)
    return e - np.nanmean(e[pre])
iD, iR = np.where(isD)[0], np.where(~isD)[0]; est = es(iD, iR)
B = np.array([es(rng.choice(iD, len(iD)), rng.choice(iR, len(iR))) for _ in range(2000)])
lo, hi = np.nanpercentile(B, 2.5, 0), np.nanpercentile(B, 97.5, 0); se = np.nanstd(B, 0)
okp = [i for i in pre if np.isfinite(est[i])][:-1]   # drop one pre coefficient (normalisation)
V = np.cov(B[:, okp].T); w = float(est[okp] @ np.linalg.solve(V, est[okp]))
from scipy.stats import chi2
okq = [i for i in post if np.isfinite(est[i])]; Vq = np.cov(B[:, okq].T); wq = float(est[okq] @ np.linalg.solve(Vq, est[okq]))
out['event_study'] = dict(coef={Q[k]: (None if not np.isfinite(est[k]) else round(float(est[k]), 4)) for k in range(nQ)},
                          se={Q[k]: (None if not np.isfinite(se[k]) else round(float(se[k]), 4)) for k in range(nQ)},
                          ci95={Q[k]: [round(float(lo[k]), 4), round(float(hi[k]), 4)] for k in range(nQ) if np.isfinite(est[k])},
                          pretrend_wald=w, pretrend_df=len(okp), pretrend_p=float(chi2.sf(w, len(okp))),
                          post_joint_wald=wq, post_joint_df=len(okq), post_joint_p=float(chi2.sf(wq, len(okq))),
                          post_mean=float(np.nanmean(est[post])), post_mean_se=float(np.nanstd(np.nanmean(B[:, post], 1))),
                          n_links=len(Lx), n_seg_D=int(isD.sum()), n_seg_R=int((~isD).sum()))
print(f"event study: pre-trend Wald {w:.2f} (df {len(okp)}, p={chi2.sf(w, len(okp)):.3f}); post joint p={chi2.sf(wq, len(okq)):.3f}; "
      f"post mean {np.nanmean(est[post]):+.3f} (s.e. {out['event_study']['post_mean_se']:.3f})", flush=True)
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(6.5, 3.2)); xs = np.arange(nQ); ok = np.isfinite(est)
ax.axhline(0, color='0.6', lw=0.8); ax.axvspan(Q.index('2025Q2') - 0.5, Q.index('2025Q2') + 0.5, color='0.92', lw=0)
ax.axvline(Q.index('2025Q2') + 0.5, color='0.4', ls='--', lw=0.8)
ax.vlines(xs[ok], lo[ok], hi[ok], color='#3a6ea5', lw=1.6); ax.plot(xs[ok], est[ok], 'o', color='#3a6ea5', ms=5)
ax.set_xticks(xs); ax.set_xticklabels(Q, rotation=60, fontsize=7); ax.set_ylabel('Dissolved minus retained\n(standardised cross-product)', fontsize=8)
ax.tick_params(axis='y', labelsize=7); [ax.spines[s].set_visible(False) for s in ('top', 'right')]
fig.tight_layout(); fig.savefig(f'../results/fig_event{TAG}_c{c}_lit{thr}.pdf'); fig.savefig(f'../results/fig_event{TAG}_c{c}_lit{thr}.png', dpi=150)

# ---------------- (2) structural SAR by link type ----------------
deg = np.zeros(n)
for i, j, _, _ in L: deg[i] += 1; deg[j] += 1
covq = np.isfinite(D).mean(1); preS = [i for i in pre if covq[i] >= COVMIN]; postS = [i for i in post if covq[i] >= COVMIN]
CELLS = np.where(np.isfinite(D[preS + postS]).all(0) & (litv > thr))[0]   # common balanced cell set for both periods
_WCACHE = {}
def fit_period(T, segD_override=None):
    cells = CELLS; pos = -np.ones(n, int); pos[cells] = np.arange(len(cells)); m = len(cells)
    Wt = {t: ([], [], []) for t in 'IDR'}
    for i, j, t, s in L:
        if pos[i] < 0 or pos[j] < 0: continue
        if segD_override is not None and t != 'I': t = 'D' if s in segD_override else 'R'
        r_, c_, v_ = Wt[t]; r_ += [pos[i], pos[j]]; c_ += [pos[j], pos[i]]; v_ += [1 / deg[i], 1 / deg[j]]
    W = {t: sp.csc_matrix((v, (r, cc)), shape=(m, m)) for t, (r, cc, v) in Wt.items()}
    key = tuple(T)
    if key not in _WCACHE:
        with np.errstate(all='ignore'): _WCACHE[key] = within(Y[T])   # cell and region x quarter effects removed within the period
    Yp = _WCACHE[key][:, cells].T               # m x T
    WY = {t: W[t] @ Yp for t in 'IDR'}; Teff = len(T) - 1; I_ = sp.identity(m, format='csc')
    def nll(th):
        A = I_ - th[0] * W['I'] - th[1] * W['D'] - th[2] * W['R']
        try: lu = spl.splu(A)
        except Exception: return 1e12
        ld = np.sum(np.log(np.abs(lu.U.diagonal())))
        e = Yp - th[0] * WY['I'] - th[1] * WY['D'] - th[2] * WY['R']; s2 = (e * e).sum() / (m * Teff)
        return -(Teff * ld - 0.5 * m * Teff * np.log(s2))
    r = minimize(nll, np.array([0.5, 0.3, 0.3]), method='Nelder-Mead', options=dict(xatol=1e-5, fatol=1e-4, maxiter=2000))
    th = r.x; h = 1e-3; H = np.zeros((3, 3))
    for a in range(3):
        for b in range(3):
            ea, eb = np.eye(3)[a] * h, np.eye(3)[b] * h
            H[a, b] = (nll(th + ea + eb) - nll(th + ea - eb) - nll(th - ea + eb) + nll(th - ea - eb)) / (4 * h * h)
    return th, np.linalg.inv(H), m, {t: int(W[t].nnz) for t in 'IDR'}
def summarize(thp, thq):
    bD0, bR0, bD1, bR1 = thp[1] / thp[0], thp[2] / thp[0], thq[1] / thq[0], thq[2] / thq[0]
    return dict(bD_pre=bD0, bR_pre=bR0, bD_post=bD1, bR_post=bR1, log_delta=float(np.log(bD1 / bD0) - np.log(bR1 / bR0)) if min(bD0, bR0, bD1, bR1) > 0 else None,
                diff_in_diff_rho=float((thq[1] - thp[1]) - (thq[2] - thp[2])))
thp, Vp, mp, nnzp = fit_period(preS); thq, Vq_, mq, nnzq = fit_period(postS)
out['sar_quarters'] = dict(pre=[Q[i] for i in preS], post=[Q[i] for i in postS], coverage_min=COVMIN)
res = summarize(thp, thq)
# delta method for log delta, periods independent
def g(x):  # x = (rhoI0, rhoD0, rhoR0, rhoI1, rhoD1, rhoR1)
    return np.log(x[4] / x[3] / (x[1] / x[0])) - np.log(x[5] / x[3] / (x[2] / x[0]))
x0 = np.r_[thp, thq]; Vx = np.zeros((6, 6)); Vx[:3, :3] = Vp; Vx[3:, 3:] = Vq_
gr = np.array([(g(x0 + np.eye(6)[k] * 1e-6) - g(x0 - np.eye(6)[k] * 1e-6)) / 2e-6 for k in range(6)]) if res['log_delta'] is not None else None
se_ld = float(np.sqrt(gr @ Vx @ gr)) if gr is not None else None
dd = np.array([0, -1, 1, 0, 1, -1]); se_dd = float(np.sqrt(dd @ Vx @ dd))
lr = np.array([0, 0, 1, 0, 0, -1]); res['retained_change_rho'] = float(thq[2] - thp[2]); res['retained_change_rho_se'] = float(np.sqrt(lr @ Vx @ lr))
res.update(rho_pre=thp.tolist(), rho_pre_se=np.sqrt(np.diag(Vp)).tolist(), rho_post=thq.tolist(), rho_post_se=np.sqrt(np.diag(Vq_)).tolist(),
           n_cells_pre=mp, n_cells_post=mq, nnz_pre=nnzp, nnz_post=nnzq, log_delta_se=se_ld, diff_in_diff_rho_se=se_dd)
if res['log_delta'] is not None:
    res['delta'] = float(np.exp(res['log_delta'])); res['delta_ci95'] = [float(np.exp(res['log_delta'] - 1.96 * se_ld)), float(np.exp(res['log_delta'] + 1.96 * se_ld))]
print(f"SAR pre  (m={mp}): rho I/D/R = {thp.round(3)} s.e. {np.sqrt(np.diag(Vp)).round(3)}", flush=True)
print(f"SAR post (m={mq}): rho I/D/R = {thq.round(3)} s.e. {np.sqrt(np.diag(Vq_)).round(3)}", flush=True)
print(f"border factors: b_D {res['bD_pre']:.3f} -> {res['bD_post']:.3f}; b_R {res['bR_pre']:.3f} -> {res['bR_post']:.3f}; "
      f"delta {res.get('delta', float('nan')):.3f} CI {res.get('delta_ci95')}; DiD in rho {res['diff_in_diff_rho']:+.3f} (s.e. {se_dd:.3f})", flush=True)
# placebo: random cross-border segments (same count as dissolved) relabelled as 'dissolved'
allseg = sorted({l[3] for l in L if l[3] is not None}); nD = sum(OLD2NEW[s[0]] == OLD2NEW[s[1]] for s in allseg); pl = []; pld = []
for k in range(NPL):
    fake = set(allseg[i] for i in rng.choice(len(allseg), nD, replace=False))
    a, _, _, _ = fit_period(preS, fake); b, _, _, _ = fit_period(postS, fake); sm = summarize(a, b); pl.append(sm['diff_in_diff_rho']); pld.append(sm['log_delta'] if sm['log_delta'] is not None else np.nan)
    if k % 20 == 19: print(f'  placebo {k + 1}/{NPL}', flush=True)
pl = np.array(pl); res['placebo_diff_in_diff_rho'] = dict(n=NPL, sd=float(np.std(pl)), p_two_sided=float(np.mean(np.abs(pl) >= abs(res['diff_in_diff_rho']))))
pld = np.array(pld); okd = np.isfinite(pld)
if res['log_delta'] is not None and okd.sum() > 10:
    sdl = float(np.std(pld[okd])); res['placebo_log_delta'] = dict(n=int(okd.sum()), mean=float(np.mean(pld[okd])), sd=sdl,
        p_two_sided=float(np.mean(np.abs(pld[okd] - np.mean(pld[okd])) >= abs(res['log_delta'] - np.mean(pld[okd])))),
        ci95_delta_post_over_pre=[float(np.exp(res['log_delta'] - 1.96 * sdl)), float(np.exp(res['log_delta'] + 1.96 * sdl))], draws=pld[okd].tolist())
    print(f"placebo log-delta: sd {sdl:.3f}, p = {res['placebo_log_delta']['p_two_sided']:.3f}, CI(post/pre ratio) {res['placebo_log_delta']['ci95_delta_post_over_pre']}", flush=True)
print(f"placebo (random segment labels, {NPL}): sd {np.std(pl):.3f}, p = {res['placebo_diff_in_diff_rho']['p_two_sided']:.3f}", flush=True)
out['sar'] = res
json.dump(out, open(f'../results/event_sar{TAG}_c{c}_lit{thr}_cov{COVMIN}.json', 'w'), indent=1, default=float)
