"""Paper B, reviewer checks (gate set). Same data preparation as b5_event_sar.py (executed up to its event-study section).
General type-level QML: y_q = sum_k rho_k A_k y_q + e_q within a period, A_k = links of type k of the full-grid row-standardised rook matrix,
cell and region x quarter effects removed within the period (optionally also cell-specific linear trends), (T - 1) or (T - 2) correction.
log_delta (paper convention, delta = omega^0 / omega^1) = log(bD0/bD1) - log(bR0/bR1), b_k = rho_k / rho_base.
Checks (argument selects one):
  season   C1: same seasons and same T: pre 2024Q2, 2024Q4, 2025Q1 vs post 2025Q4, 2026Q1, 2026Q2
  presplit C2: placebo reform inside the pre-period with the real labels: 'pre' = first five main pre quarters, 'post' = last three
  no25q1   C3: main specification without 2025Q1
  district C5: internal links split into same harmonised district (Is) and different district of the same old province (Ic); base = Is
  loo      C6: leave one new (merged) province out (its cells dropped), main specification
  trend    C7: main specification with cell-specific linear trends removed within each period
  fake     C8: rolling fake reform dates (8 pre quarters, one excluded quarter, 3 post quarters), all before 2025Q2; actual = same window
               around 2025Q2 (meant for the NO2 panel: PANEL=... TRANSFORM=level TAG=_no2 python3 b10_checks.py fake 0)
  national C10 (positive control): border panel of b11 (PANEL=../data/VIIRS_BlackMarble/grid005_border/panel.npz TAG=_border);
               link types I, D, R, F (both cells abroad), N_<country> (Vietnam - Laos/Cambodia/China); b_k = rho_k/rho_I by period
  hqml     M7.5: main specification by QML with error variances specific to quintiles of pre-reform radiance (fit_hqml)
  spec     M2.6: one cell of the specification curve (COVMIN env, c, lit_threshold arguments)
  mde      C9: minimum detectable effect from the randomisation s.d. of the main specification, by number of post quarters
Usage: [PANEL=... TRANSFORM=level TAG=_no2] python3 b10_checks.py <check> [c] [lit_threshold]  -> ../results/check_<check><TAG>.json"""
import sys, os, json, collections, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
from scipy.optimize import minimize
check = sys.argv[1]; c_ = sys.argv[2] if len(sys.argv) > 2 else '0.5'; thr_ = sys.argv[3] if len(sys.argv) > 3 else '0.0'
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'b5_event_sar.py')).read()
sys.argv = ['b5_event_sar.py', c_, thr_, '0', '0.8']
exec(src.split('# ---------------- (1) event study')[0])
from prov_codes import OLD2NEW
TAG = os.environ.get('TAG', '')
deg = np.zeros(n)
for i, j, _, _ in L: deg[i] += 1; deg[j] += 1
dist_ = Z['district'] if 'district' in Z.files else None
COVMIN = float(os.environ.get('COVMIN', '0.8'))   # quarter coverage threshold (specification curve)
covq = np.isfinite(D).mean(1); preS = [i for i in pre if covq[i] >= COVMIN]; postS = [i for i in post if covq[i] >= COVMIN]
def detrend(Dp):
    t = np.arange(Dp.shape[0]) - (Dp.shape[0] - 1) / 2; M_ = np.isfinite(Dp); out = Dp.copy()
    for k in range(Dp.shape[1]):
        m_ = M_[:, k]
        if m_.sum() >= 3: tt = t[m_] - t[m_].mean(); out[m_, k] = Dp[m_, k] - tt * (tt @ Dp[m_, k]) / (tt @ tt)
    return out
def fit(T, cells, typer, types, trend=False):
    pos = -np.ones(n, int); pos[cells] = np.arange(len(cells)); m = len(cells)
    Wt = {t: ([], [], []) for t in types}
    for i, j, t, s in L:
        if pos[i] < 0 or pos[j] < 0: continue
        k = typer(i, j, t, s)
        if k is None: continue
        r_, c2, v_ = Wt[k]; r_ += [pos[i], pos[j]]; c2 += [pos[j], pos[i]]; v_ += [1 / deg[i], 1 / deg[j]]
    W = [sp.csc_matrix((v, (r, cc)), shape=(m, m)) for (r, cc, v) in (Wt[t] for t in types)]
    with np.errstate(all='ignore'): Dp = within(Y[T])
    if trend: Dp = detrend(Dp)
    Yp = Dp[:, cells].T; WY = [w @ Yp for w in W]; Teff = len(T) - 1 - int(trend); I_ = sp.identity(m, format='csc')
    def nll(th):
        A = I_ - sum(a * w for a, w in zip(th, W))
        try: lu = spl.splu(A)
        except Exception: return 1e12
        e = Yp - sum(a * wy for a, wy in zip(th, WY)); s2 = (e * e).sum() / (m * Teff)
        return -(Teff * np.sum(np.log(np.abs(lu.U.diagonal()))) - 0.5 * m * Teff * np.log(s2))
    r = minimize(nll, np.r_[0.5, [0.3] * (len(types) - 1)], method='Nelder-Mead', options=dict(xatol=1e-5, fatol=1e-4, maxiter=4000))
    return dict(zip(types, map(float, r.x))), m, {t: len(Wt[t][0]) // 2 for t in types}
def fit_hqml(T, cells, typer, types, trend=False, ngroups=5):
    """Gaussian QML with group-specific error variances: cells are grouped by quintiles of pre-reform mean radiance (litv) and each
    group g has its own sigma_g^2 (concentrated out). Allows the noise of dark and lit cells to differ (reviewer M7.5)."""
    pos = -np.ones(n, int); pos[cells] = np.arange(len(cells)); m = len(cells)
    Wt = {t: ([], [], []) for t in types}
    for i, j, t, s in L:
        if pos[i] < 0 or pos[j] < 0: continue
        k = typer(i, j, t, s)
        if k is None: continue
        r_, c2, v_ = Wt[k]; r_ += [pos[i], pos[j]]; c2 += [pos[j], pos[i]]; v_ += [1 / deg[i], 1 / deg[j]]
    W = [sp.csc_matrix((v, (r, cc)), shape=(m, m)) for (r, cc, v) in (Wt[t] for t in types)]
    with np.errstate(all='ignore'): Dp = within(Y[T])
    if trend: Dp = detrend(Dp)
    Yp = Dp[:, cells].T; WY = [w @ Yp for w in W]; Teff = len(T) - 1 - int(trend); I_ = sp.identity(m, format='csc')
    lv = litv[cells]; edges = np.quantile(lv, np.linspace(0, 1, ngroups + 1)[1:-1]); grp = np.searchsorted(edges, lv, side='right')
    def nll(th):
        A = I_ - sum(a * w for a, w in zip(th, W))
        try: lu = spl.splu(A)
        except Exception: return 1e12
        e = Yp - sum(a * wy for a, wy in zip(th, WY)); ss = 0.0
        for g in range(ngroups):
            sel = grp == g; mg = sel.sum(); ss += 0.5 * mg * Teff * np.log((e[sel] ** 2).sum() / (mg * Teff))
        return -(Teff * np.sum(np.log(np.abs(lu.U.diagonal()))) - ss)
    r = minimize(nll, np.r_[0.5, [0.3] * (len(types) - 1)], method='Nelder-Mead', options=dict(xatol=1e-5, fatol=1e-4, maxiter=4000))
    return dict(zip(types, map(float, r.x))), m, {t: len(Wt[t][0]) // 2 for t in types}
std_typer = lambda i, j, t, s: t
def delta_from(r0, r1, base='I'):
    b = lambda r, k: r[k] / r[base]
    ok = min(b(r0, 'D'), b(r1, 'D'), b(r0, 'R'), b(r1, 'R')) > 0
    return dict(bD0=b(r0, 'D'), bD1=b(r1, 'D'), bR0=b(r0, 'R'), bR1=b(r1, 'R'),
                delta=float(np.exp(np.log(b(r0, 'D') / b(r1, 'D')) - np.log(b(r0, 'R') / b(r1, 'R')))) if ok else None)
def cells_for(Ts, extra=None):
    ok = np.isfinite(D[sorted(set(sum(Ts, [])))]).all(0) & (litv > float(thr_))
    if extra is not None: ok &= extra
    return np.where(ok)[0]
qi = {q: k for k, q in enumerate(Q)}; out = dict(check=check, c=float(c_), lit=float(thr_), tag=TAG)
if check in ('batch',):
    # comovement weights by processing batch (quarters with >= 80% coverage inside each batch; own balanced cells)
    BATCH = {'A (2022-11 to 2024-02, reprocessed 2025)': ['2022Q4', '2023Q1', '2023Q2', '2023Q3', '2023Q4', '2024Q1'],
             'B (2024-03 to 2024-12, reprocessed 2025)': ['2024Q2', '2024Q3', '2024Q4'], 'C (2025, reprocessed 2026)': ['2025Q1', '2025Q2', '2025Q3', '2025Q4'],
             'D (2026, forward processing)': ['2026Q1', '2026Q2', '2026Q3']}
    res = {}
    for lab, qs in BATCH.items():
        Tb = [qi[q] for q in qs if q in qi and covq[qi[q]] >= COVMIN]
        if len(Tb) < 2: res[lab] = dict(quarters=[Q[k] for k in Tb], note='fewer than two quarters'); continue
        cells = cells_for([Tb]); r, m, nl = fit(Tb, cells, std_typer, 'IDR'); h, _, _ = fit_hqml(Tb, cells, std_typer, 'IDR')
        res[lab] = dict(quarters=[Q[k] for k in Tb], cells=m, qml=r, hqml=h, bD=r['D'] / r['I'], bR=r['R'] / r['I'], bD_h=h['D'] / h['I'], bR_h=h['R'] / h['I'])
        print(lab, res[lab]['quarters'], m, round(res[lab]['bD'], 3), round(res[lab]['bR'], 3), round(res[lab]['bD_h'], 3), round(res[lab]['bR_h'], 3), flush=True)
    out['batches'] = res
elif check in ('presplit_hq', 'wbatch', 'wbatch_hq'):
    F_ = fit_hqml if check.endswith('_hq') else fit
    if check == 'presplit_hq': T0, T1 = preS[:5], preS[5:]
    else: T0, T1 = [qi[q] for q in ('2022Q4', '2023Q1', '2023Q2')], [qi[q] for q in ('2023Q4', '2024Q1')]   # inside batch A
    cells = cells_for([T0, T1]); r0, m, nl = F_(T0, cells, std_typer, 'IDR'); r1, _, _ = F_(T1, cells, std_typer, 'IDR')
    out.update(pre=[Q[k] for k in T0], post=[Q[k] for k in T1], cells=m, rho_pre=r0, rho_post=r1, **delta_from(r0, r1))
elif check == 'het':
    # heterogeneity among dissolved segments: D split into two groups g in {a, b}; delta_g = (rho_Dg0/rho_Dg1)/(rho_R0/rho_R1);
    # permutation test of log delta_a - log delta_b by reassigning the group label across the 30 dissolved segments (NPERM env)
    NPERM = int(os.environ.get('NPERM', '200')); EST_ = fit_hqml if os.environ.get('EST') == 'hqml' else fit
    from prov_codes import OLD2NEW
    size = collections.Counter(OLD2NEW.values()); segs = sorted({l[3] for l in L if l[3] is not None and l[2] == 'D'})
    segl = {}
    for i, j, t, s_ in L:
        if t == 'D': segl.setdefault(s_, []).append(np.sqrt(max(litv[i], 0) * max(litv[j], 0)))
    lit_med = np.median([np.mean(v) for v in segl.values()])
    splits = {'three_vs_two': {s_: size[OLD2NEW[s_[0]]] == 3 for s_ in segs}, 'lit_vs_dark': {s_: np.mean(segl[s_]) > lit_med for s_ in segs}}
    cells = cells_for([preS, postS]); res = {}
    def est(lab):
        typer = lambda i, j, t, s_: ('Da' if lab[s_] else 'Db') if t == 'D' else t
        r0 = EST_(preS, cells, typer, ['I', 'Da', 'Db', 'R'])[0]; r1 = EST_(postS, cells, typer, ['I', 'Da', 'Db', 'R'])[0]
        la_ = np.log(r0['Da'] / r1['Da']) - np.log(r0['R'] / r1['R']) if min(r0['Da'], r1['Da']) > 0 else np.nan
        lb_ = np.log(r0['Db'] / r1['Db']) - np.log(r0['R'] / r1['R']) if min(r0['Db'], r1['Db']) > 0 else np.nan
        return la_, lb_
    rng = np.random.default_rng(5)
    for nm, lab in splits.items():
        la_, lb_ = est(lab); vals = list(lab.values()); perm = []
        for _ in range(NPERM):
            pv = rng.permutation(vals); a_, b_ = est(dict(zip(segs, pv))); perm.append(a_ - b_)
        perm = np.array(perm); perm = perm[np.isfinite(perm)]; d_ = la_ - lb_
        res[nm] = dict(n_a=int(sum(vals)), n_b=int(len(vals) - sum(vals)), delta_a=float(np.exp(la_)), delta_b=float(np.exp(lb_)), p_diff=float(np.mean(np.abs(perm) >= abs(d_))), nperm=int(len(perm)))
        print(nm, res[nm], flush=True)
    out.update(estimator=os.environ.get('EST', 'qml'), het=res)
elif check == 'spec':
    cells = cells_for([preS, postS]); r0, m, nl = fit(preS, cells, std_typer, 'IDR'); r1, _, _ = fit(postS, cells, std_typer, 'IDR')
    out.update(covmin=COVMIN, pre=[Q[k] for k in preS], post=[Q[k] for k in postS], cells=m, links=nl, rho_pre=r0, rho_post=r1, **delta_from(r0, r1))
elif check in ('season', 'presplit', 'no25q1', 'trend'):
    if check == 'season': T0 = [qi[q] for q in ('2024Q2', '2024Q4', '2025Q1')]; T1 = [qi[q] for q in ('2025Q4', '2026Q1', '2026Q2')]
    elif check == 'presplit': T0, T1 = preS[:5], preS[5:]
    elif check == 'no25q1': T0 = [k for k in preS if Q[k] != '2025Q1']; T1 = postS
    else: T0, T1 = preS, postS
    cells = cells_for([T0, T1]); tr = check == 'trend'
    r0, m, nl = fit(T0, cells, std_typer, 'IDR', tr); r1, _, _ = fit(T1, cells, std_typer, 'IDR', tr)
    out.update(pre=[Q[k] for k in T0], post=[Q[k] for k in T1], cells=m, links=nl, rho_pre=r0, rho_post=r1, **delta_from(r0, r1))
elif check == 'district':
    cells = cells_for([preS, postS])
    def typer(i, j, t, s): return ('Is' if dist_[i] == dist_[j] else 'Ic') if t == 'I' else t
    r0, m, nl = fit(preS, cells, typer, ['Is', 'Ic', 'D', 'R']); r1, _, _ = fit(postS, cells, typer, ['Is', 'Ic', 'D', 'R'])
    bc0, bc1 = r0['Ic'] / r0['Is'], r1['Ic'] / r1['Is']
    out.update(cells=m, links=nl, rho_pre=r0, rho_post=r1, bIc0=bc0, bIc1=bc1, delta_district=bc0 / bc1, **delta_from(r0, r1, base='Is'))
elif check == 'loo':
    merged = sorted({OLD2NEW[o] for o in OLD2NEW if sum(OLD2NEW[x] == OLD2NEW[o] for x in OLD2NEW) > 1}); res = {}
    for p in merged:
        cells = cells_for([preS, postS], extra=(new != p))
        r0, m, _ = fit(preS, cells, std_typer, 'IDR'); r1, _, _ = fit(postS, cells, std_typer, 'IDR')
        res[p] = dict(cells=m, rho_D_post=r1['D'], **delta_from(r0, r1)); print(p, round(r1['D'], 3), res[p]['delta'], flush=True)
    out['loo'] = res; dl = [v['delta'] for v in res.values() if v['delta']]; out.update(n=len(res), delta_min=min(dl), delta_max=max(dl),
        rhoD1_min=min(v['rho_D_post'] for v in res.values()), rhoD1_max=max(v['rho_D_post'] for v in res.values()))
elif check == 'hqml':
    cells = cells_for([preS, postS]); r0, m, nl = fit_hqml(preS, cells, std_typer, 'IDR'); r1, _, _ = fit_hqml(postS, cells, std_typer, 'IDR')
    q0, _, _ = fit(preS, cells, std_typer, 'IDR'); q1, _, _ = fit(postS, cells, std_typer, 'IDR')
    out.update(cells=m, links=nl, rho_pre=r0, rho_post=r1, qml_rho_pre=q0, qml_rho_post=q1, **delta_from(r0, r1))
elif check == 'national':
    FOR = ('LAO', 'KHM', 'CHN'); types = ['I', 'D', 'R', 'F', 'N_LAO', 'N_KHM', 'N_CHN']
    def typer(i, j, t, s):
        fi, fj = old[i] in FOR, old[j] in FOR
        if fi and fj: return 'F'
        if fi or fj: return 'N_' + (old[i] if fi else old[j])
        return t
    cells = cells_for([preS, postS]); r0, m, nl = fit(preS, cells, typer, types); r1, _, _ = fit(postS, cells, typer, types)
    out.update(cells=m, cells_foreign=int(sum(old[k] in FOR for k in cells)), links=nl, rho_pre=r0, rho_post=r1,
               b_pre={k: r0[k] / r0['I'] for k in types[1:]}, b_post={k: r1[k] / r1['I'] for k in types[1:]})
elif check == 'fake':
    cov = np.isfinite(D).mean(1); Qok = [k for k in range(len(Q)) if cov[k] >= 0.8]; PRELEN = int(os.environ.get('PRELEN', '8')); POSTLEN = int(os.environ.get('POSTLEN', '3'))
    def win(k0):   # k0 = index of the excluded (reform) quarter
        T0 = [k for k in Qok if k0 - PRELEN <= k < k0]; T1 = [k for k in Qok if k0 < k <= k0 + POSTLEN]; return T0, T1
    def est(k0):
        T0, T1 = win(k0); cells = cells_for([T0, T1]); r0, m, _ = fit(T0, cells, std_typer, 'IDR'); r1, _, _ = fit(T1, cells, std_typer, 'IDR')
        return dict(reform=Q[k0], pre=[Q[k] for k in T0], post=[Q[k] for k in T1], cells=m, **delta_from(r0, r1))
    act = est(qi['2025Q2']); fakes = []
    for k0 in range(PRELEN + 1, qi['2025Q2'] - POSTLEN):
        e = est(k0); fakes.append(e); print(e['reform'], e['delta'], flush=True)
    ld = np.array([np.log(f['delta']) for f in fakes if f['delta']]); la = np.log(act['delta'])
    out.update(actual=act, fakes=fakes, n_fake=len(ld), sd_log_fake=float(ld.std()), mean_log_fake=float(ld.mean()),
               p_two_sided=float(np.mean(np.abs(ld - ld.mean()) >= abs(la - ld.mean()))), share_fake_above_actual=float(np.mean(ld >= la)))
elif check == 'mde':
    M_ = json.load(open(f'../results/event_sar_c{c_}_lit{thr_}_cov0.8.json'))['sar']; sd = M_['placebo_log_delta']['sd']; k = 2.80   # 1.96 + 0.84
    Tp = len(M_['rho_post']) and 3
    out.update(sd_log=sd, mde_log=k * sd, mde_delta=float(np.exp(-k * sd)), mde_increase=float(np.exp(k * sd) - 1),
               by_post_quarters={q: dict(mde_delta=float(np.exp(-k * sd * np.sqrt((Tp - 1) / (q - 1)))), mde_increase=float(np.exp(k * sd * np.sqrt((Tp - 1) / (q - 1))) - 1)) for q in (3, 4, 6, 8, 12)},
               note='approximation: the whole variance of log delta scaled by (3 - 1)/(T_post - 1), i.e. as if all of it came from the post-period estimates')
json.dump(out, open(f'../results/check_{check}{TAG}' + (f"_post{os.environ.get('POSTLEN', '3')}" if check == 'fake' and os.environ.get('POSTLEN') else '') + ('_' + os.environ.get('EST', 'qml') if check == 'het' else '') + (f'_c{c_}_lit{thr_}_cov{COVMIN}' if check == 'spec' else '') + '.json', 'w'), indent=1, default=float)
print(json.dumps({k: v for k, v in out.items() if k != 'loo'}, default=lambda x: round(float(x), 3)))
