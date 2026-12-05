"""Paper B, JRS version B (screening procedure): latex/jrs_B/paperB_jrsB.tex and paperB_supplementB.tex from latex/jrs_B/tpl.tex.
Every number comes from ../results/B/*.json (row-normalised estimator) and ../results/plan_value.json; claims made in the text are asserted."""
import json, glob, math, re, os, numpy as np
R = '../results/'; RB = R + 'B/'; L = '../latex/'; OUT = L + 'jrs_B/'
J = lambda f: json.load(open(f)); f2 = lambda x: f'{x:.2f}'; f3 = lambda x: f'{x:.3f}'; mth = lambda x, d=3: f'{x:.{d}f}'
T = {}
M = J(RB + 'main_norm.json'); h, q = M['hqml'], M['qml']
def dlog(e, k): return e['post']['x'][k] - e['pre']['x'][k], math.hypot(e['post']['se_x'][k], e['pre']['se_x'][k])
dR, dRse = dlog(h, 2); qdR, qdRse = dlog(q, 2)
T.update(PREQ=', '.join(M['pre']), POSTQ=', '.join(M['post']), NCELL=f"{M['cells']:,}".replace(',', '{,}'), BD0=f2(h['pre']['b']['D']), BR0=f2(h['pre']['b']['R']),
         BD1=f2(h['post']['b']['D']), QBD0=f2(q['pre']['b']['D']), QBR0=f2(q['pre']['b']['R']), DH=f2(h['delta']), DQ=f2(q['delta']), DR=mth(dR), DRSE=f3(dRse), QDR=mth(qdR), QDRSE=f3(qdRse),
         INVD=mth(100 * (1 / h['delta'] - 1), 0), SEH=f3(h['log_delta_se_hessian']), RHO0=f2(h['pre']['rho']),
         NI=f"{h['pre']['links']['I']:,}".replace(',', '{,}'), ND=str(h['pre']['links']['D']), NR=str(h['pre']['links']['R']), LPS=f"{(h['pre']['links']['D'] + h['pre']['links']['R']) / 134:.1f}")
assert h['delta'] > 1 and h['post']['b']['D'] < h['pre']['b']['D']
rho = h['pre']['rho']; z = (1 - math.sqrt(1 - rho ** 2)) / rho; z2 = (1 - math.sqrt(1 - rho)) ** 2 / rho
T.update(EF_CHAIN=f2(1 / math.log(1 / z)), EF_ROOK=f2(1 / math.log(1 / z2)))
vpart = lambda e, per: e[per]['V_x'][1][1] + e[per]['V_x'][2][2] - 2 * e[per]['V_x'][1][2]
T['VPRE'] = f"{100 * vpart(h, 'pre') / (vpart(h, 'pre') + vpart(h, 'post')):.0f}"
# feasible-plan inference (pooled chains and by chain; plans are stored chain by chain, 400 each)
dr = {}
for f in glob.glob(RB + 'ri_mh006_hqml_[0-9]*_[0-9]*.json'):
    d = J(f)
    for k, x in enumerate(d['draws']): dr[d['first'] + k] = x['log_delta']
ld = np.array([dr[k] for k in sorted(dr)]); assert len(ld) == 2000 and np.isfinite(ld).all(); la = h['log_delta']
def infer(x):
    return float(np.mean(np.abs(x - np.median(x)) >= abs(la - np.median(x)))), math.exp(la - np.quantile(x, 0.975)), math.exp(la - np.quantile(x, 0.025))
p, lo, hi = infer(ld); ch = [infer(ld[400 * c:400 * (c + 1)]) for c in range(5)]; sd = float(ld.std())
T.update(RI_P=f2(p), DLO=f2(lo), DHI=f2(hi), INC2=str(round(100 * (1 / lo - 1))), RI_SD=f3(sd), NPLAN='2{,}000', PCH_MIN=f2(min(c[0] for c in ch)), PCH_MAX=f2(max(c[0] for c in ch)),
         LO_MIN=f2(min(c[1] for c in ch)), LO_MAX=f2(max(c[1] for c in ch)), MDE3=str(round(100 * (math.exp(2.80 * sd) - 1))), CAP=str(round(100 * (1 / h['pre']['b']['D'] - 1))), D_L=f2(abs(la)))
assert 100 * (math.exp(2.80 * sd) - 1) > 100 * (1 / h['pre']['b']['D'] - 1) and lo < h['pre']['b']['D']
row = lambda e, lab, d: f"{e} & {lab} & {f3(d['rho'])} & {f3(d['b']['D'])} ({f3(d['se_x'][1])}) & {f3(d['b']['R'])} ({f3(d['se_x'][2])})\\\\"
T['SAR_ROWS'] = '\n'.join([row('hQML (main)', 'Pre-merger', h['pre']), row('', 'Post-merger', h['post']),
    f"\\multicolumn{{5}}{{l}}{{\\quad $\\hat\\delta={T['DH']}$; s.e.\\ of $\\log\\hat\\delta$: {T['SEH']} (Hessian), {T['RI_SD']} (plans); $p={T['RI_P']}$; 95\\% set $[{T['DLO']},{T['DHI']}]$}}\\\\\\addlinespace",
    row('QML', 'Pre-merger', q['pre']), row('', 'Post-merger', q['post']), f"\\multicolumn{{5}}{{l}}{{\\quad $\\hat\\delta={T['DQ']}$; s.e.\\ of $\\log\\hat\\delta$: {f3(q['log_delta_se_hessian'])} (Hessian)}}\\\\"])
TC = J(RB + 'theory_counts.json'); pi_ = list(TC['pure_interior_by_group'].values()); lm = TC['links_per_segment_min_max']
assert min(pi_) >= 1 and TC['links_total']['D'] == h['pre']['links']['D'] and TC['links_total']['R'] == h['pre']['links']['R']
T.update(PI_MIN=str(min(pi_)), PI_MAX=str(max(pi_)), C3_D=str(TC['links_condition_iii']['D']), C3_R=str(TC['links_condition_iii']['R']), SEG_D=str(TC['segments_in_sample']['D']),
         SEG_R=str(TC['segments_in_sample']['R']), LMIN=str(min(lm['D'][0], lm['R'][0])), LMAX=str(max(lm['D'][1], lm['R'][1])), SEFF_D=f"{TC['effective_segments']['D']:.1f}", SEFF_R=f"{TC['effective_segments']['R']:.1f}")
# H5: variance and the number of post-merger quarters
gv = np.array([0, 1, -1]); vh0 = float(gv @ np.array(h['pre']['V_x']) @ gv); vh3 = float(gv @ np.array(h['post']['V_x']) @ gv); vh2 = J(RB + 'post2_actual_hessian.json')['var_log_ratio']
dr3 = {}; dr2 = {}
for f_ in glob.glob(RB + 'ri_mh006_hqml_[0-9]*_[0-9]*.json'):
    d = J(f_)
    for k, x in enumerate(d['draws']): dr3[d['first'] + k] = math.log(x['pre']['D'] / x['pre']['R'])
for f_ in glob.glob(RB + 'post2_[0-9]*_[0-9]*.json'):
    d = J(f_)
    for k, x in enumerate(d['draws']): dr2[d['first'] + k] = math.log(x['D'] / x['R'])
assert len(dr2) == 2000 and len(dr3) == 2000
ld2 = np.array([dr3[k] - dr2[k] for k in range(2000)]); pv3 = float(ld.var()); pv2 = float(ld2.var()); T0n, T1n = len(M_pre := h['pre'].get('quarters', [0] * 8)), 3
assert abs(math.sqrt(vh0 + vh3) - h['log_delta_se_hessian']) < 1e-6 and T0n == 8
a2 = J(RB + 'post2_-1_0.json')['draws'][0]; la2 = math.log(h['pre']['b']['D'] / h['pre']['b']['R']) - math.log(a2['D'] / a2['R'])
T.update(D2=f2(math.exp(la2)), P2=f2(float(np.mean(np.abs(ld2 - np.median(ld2)) >= abs(la2 - np.median(ld2))))))
v1 = vh3 * (T1n - 1); thr = (math.log(1 / h['pre']['b']['D']) / 2.80) ** 2; t1cap = next(t for t in range(2, 200) if vh0 + v1 / (t - 1) <= thr); rat3 = pv3 / (vh0 + vh3)
T.update(VH0=f'{vh0:.4f}', VH3=f'{vh3:.4f}', VH2=f'{vh2:.4f}', VT0=f3(vh0 * 7), VT3=f3(v1), VT2=f3(vh2 * 1), PV3=f3(pv3), PV2=f3(pv2), SD2=f3(math.sqrt(pv2)), RAT3=f'{rat3:.1f}',
         RAT2=f'{pv2 / (vh0 + vh2):.1f}', T1CAP=str(t1cap), MDEPRE=str(round(100 * (math.exp(2.80 * math.sqrt(rat3 * vh0)) - 1))))
# H6: pooled weights; H3: component without borders
PW = J(RB + 'pooled_weights.json'); ps = PW['summary']
assert abs(ps['sum_D']) < 1e-6 and abs(ps['sum_R']) < 1e-6 and np.allclose(np.sqrt(np.diag(np.array(PW['pre']['V_beta']))), h['pre']['se_x'], rtol=1e-3) and np.allclose(PW['post']['PiL'], np.eye(3), atol=1e-6)
T.update(PW_DMIN=f2(ps['pre']['min_D']), PW_DMAX=f2(ps['pre']['max_D']), PW_CORR=f2(ps['pre']['corr_D_links']), PW_ED0=f"{ps['pre']['eff_D']:.1f}", PW_ED1=f"{ps['post']['eff_D']:.1f}",
         PW_ER0=f"{ps['pre']['eff_R']:.1f}", PW_ER1=f"{ps['post']['eff_R']:.1f}", PW_HD=f2(ps['half_l1_D']), PW_HR=f2(ps['half_l1_R']))
AT = J(RB + 'attenuation.json'); ar = {(x['scenario'], x['design'], x['share']): x for x in AT['results']}; shs = (0.1, 0.25, 0.5)
for sc in ('pre', 'post'): assert abs(ar[(sc, 'none', 0.0)]['bD'] - ar[(sc, 'none', 0.0)]['true_bD']) < 1e-4 and abs(ar[(sc, 'none', 0.0)]['bR'] - ar[(sc, 'none', 0.0)]['true_bR']) < 1e-4
kap = lambda de: ', '.join(f2((1 - ar[('pre', de, s_)]['bR']) / (1 - ar[('pre', de, s_)]['true_bR'])) for s_ in shs)
def dl(de, s_):
    a0, a1 = ar[('pre', de, s_)], ar[('post', de, s_)]
    return (math.log(a0['bD'] / a1['bD']) - math.log(a0['bR'] / a1['bR'])) / math.log(a0['true_bD'] / a1['true_bD'])
ones = [ar[('post', de, s_)]['bD'] for de in ('white', 'smooth') for s_ in shs]
assert all(abs(ar[('pre', 'smooth', s_)]['rho'] - AT['rho_true']) < 5e-4 for s_ in shs)
T.update(AT_ONE=f'{min(ones):.2f}--{max(ones):.2f}', AT_W=kap('white'), AT_S=kap('smooth'), AT_RHO=', '.join(f2(ar[('pre', 'white', s_)]['rho']) for s_ in shs),
         AT_DW=', '.join(f2(dl('white', s_)) for s_ in shs), AT_DS=', '.join(f2(dl('smooth', s_)) for s_ in shs))
I = J(RB + 'info.json'); T.update(EIG0=f"{min(I['pre']['eig_schur']):.0f}", EIG1=f"{min(I['post']['eig_schur']):.0f}", COND0=f"{I['pre']['cond_schur']:.0f}", COND1=f"{I['post']['cond_schur']:.0f}")
assert len(I['pre']['profile_local_maxima_bD']) == 1 and len(I['post']['profile_local_maxima_bD']) == 1
# recovery simulation
rfs = glob.glob(RB + 'extra_recov_s*.json')
rc = {d0: (np.array(sum((J(f)['recov'][d0]['draws'] for f in rfs), [])), J(rfs[0])['recov'][d0]['true']) for d0 in ('1.0', '0.67')}
a1, t1 = rc['1.0']; a2, t2 = rc['0.67']
T.update(REC_N=str(len(a1)), REC_M1=mth(a1[:, 0].mean()), REC_S1=f3(a1[:, 0].std()), REC_M2=mth(a2[:, 0].mean()), REC_S2=f3(a2[:, 0].std()), REC_T2=mth(t2['log_delta']))
ms = lambda a, k: f'{a[:, k].mean():.3f} ({a[:, k].std():.3f})'
rr = [('$\\rho_0$', lambda t: t['pre']['rho'], 5), ('$b_{\\mathrm D}^0$', lambda t: t['pre']['D'], 1), ('$b_{\\mathrm R}^0$', lambda t: t['pre']['R'], 2), ('$\\rho_1$', lambda t: t['post']['rho'], 6),
      ('$b_{\\mathrm D}^1$', lambda t: t['post']['D'], 3), ('$b_{\\mathrm R}^1$', lambda t: t['post']['R'], 4), ('$\\log\\delta$', lambda t: t['log_delta'], 0)]
T['REC_ROWS'] = '\n'.join(f'{lab} & ${g(t1):.3f}$ & ${ms(a1, k)}$ & ${g(t2):.3f}$ & ${ms(a2, k)}$\\\\' for lab, g, k in rr)
S = J(RB + 'norm_selection.json')['links']; T.update(SEL_I=f"{100 * S['I']['share']:.0f}", SEL_D=f"{100 * S['D']['share']:.0f}", SEL_R=f"{100 * S['R']['share']:.0f}")
PV = J(R + 'plan_value.json'); l0 = np.concatenate([J(f)['links'] for f in glob.glob(RB + 'mh_l0.0_c*.json')])
T.update(PV_ACT=str(PV['actual_links']), PV_TOT=f"{PV['total_cross_links']:,}".replace(',', '{,}'), PV_PCT=f"{100 * np.mean(l0 < PV['actual_links']):.0f}")
chn = [J(RB + f'mh_l0.06_c{c}.json') for c in range(5)]; ml = [float(np.mean(c['links'])) for c in chn]
T.update(LAM='0.06', MH_LMIN=f'{min(ml):.0f}', MH_LMAX=f'{max(ml):.0f}', MH_SHARE=f"{100 * np.mean([c['share_actual_groups'] for c in chn]):.0f}")
# other borders
Dn = J(RB + 'norm_district.json'); N5 = J(RB + 'norm_national_border.json'); N20 = J(RB + 'norm_national_border20.json'); DK = J(RB + 'extra_dark.json'); PQ = J(RB + 'extra_provq.json')
intl = ('N_LAO', 'N_KHM', 'N_CHN'); nq = [N5['qml']['pre'][k] for k in intl]
brs = [h['pre']['b']['R'], q['pre']['b']['R'], N5['hqml']['pre']['R'], N5['qml']['pre']['R']]; bds = [h['pre']['b']['D'], q['pre']['b']['D'], N5['hqml']['pre']['D'], N5['qml']['pre']['D']]
T.update(IC0=f2(Dn['hqml']['pre']['Ic']), IC1=f2(Dn['hqml']['post']['Ic']), N5_D=f2(N5['hqml']['pre']['D']), N5_R=f2(N5['hqml']['pre']['R']), N5_LAO=f2(N5['hqml']['pre']['N_LAO']),
         N5_KHM=f2(N5['hqml']['pre']['N_KHM']), N5_CHN=f2(N5['hqml']['pre']['N_CHN']), NQ_MIN=f2(min(nq)), NQ_MAX=f2(max(nq)), BR_LO=f2(min(brs)), BR_HI=f2(max(brs)), BD_LO=f2(min(bds)), BD_HI=f2(max(bds)),
         DK_H=f2(DK['hqml']['pre']['K']), DK_Q=f2(DK['qml']['pre']['K']), DK_N=f"{DK['hqml']['links']['K']:,}".replace(',', '{,}'), DK_BD=f2(DK['hqml']['pre']['D']), DK_BR=f2(DK['hqml']['pre']['R']),
         PQ_BD=f2(PQ['hqml']['pre']['D']), PQ_BR=f2(PQ['hqml']['pre']['R']))
assert DK['hqml']['pre']['K'] > 1 and Dn['hqml']['pre']['Ic'] > max(brs)
lk5 = N5['hqml']['links']; lk20 = N20['hqml']['links']
rows = [f"District border (same old province) & {f2(Dn['hqml']['pre']['Ic'])} ({Dn['hqml']['links']['Ic']:,}) & {f2(Dn['qml']['pre']['Ic'])} & -- & --\\\\".replace(',', '{,}'),
        f"Dark cells within a province & {T['DK_H']} ({T['DK_N']}) & {T['DK_Q']} & -- & --\\\\"]
rows += [f"{a} & {f2(N5['hqml']['pre'][k])} ({lk5[k]}) & {f2(N5['qml']['pre'][k])} & {f2(N20['hqml']['pre'][k])} ({lk20[k]}) & {f2(N20['qml']['pre'][k])}\\\\" for a, k in
         [('Dissolved provincial border', 'D'), ('Retained provincial border', 'R'), ('Vietnam--Laos', 'N_LAO'), ('Vietnam--Cambodia', 'N_KHM'), ('Vietnam--China', 'N_CHN')]]
T['POS_ROWS'] = '\n'.join(rows)
# placebos
g = lambda ck: J(RB + f'norm_{ck}.json'); PS, WB, SE, N25, R20, LO, BT = g('presplit'), g('wbatch'), g('season'), g('no25q1'), g('reform_20km'), g('loo'), g('batch')
dl = lambda d, e: f2(d[e]['delta'])
T.update(PS_H=dl(PS, 'hqml'), WB_H=dl(WB, 'hqml'), SE_H=dl(SE, 'hqml'), N25_H=dl(N25, 'hqml'), LOO_MIN=f2(LO['delta_min']), LOO_MAX=f2(LO['delta_max']), R20_N=str(R20['hqml']['cells']),
         PS_L=f2(abs(math.log(PS['hqml']['delta']))), WB_L=f2(abs(math.log(WB['hqml']['delta']))))
assert PS['hqml']['delta'] > 1 > WB['hqml']['delta'] and min(abs(math.log(PS['hqml']['delta'])), abs(math.log(WB['hqml']['delta']))) >= abs(la)
bt = [BT[k]['hqml'] for k in 'ABCD']; lst = lambda v: ', '.join(f2(x) for x in v[:-1]) + ' and ' + f2(v[-1])
T.update(BT_D=lst([b['D'] for b in bt]), BT_R=lst([b['R'] for b in bt])); assert bt[3]['D'] < min(b['D'] for b in bt[:3]) - 0.2
T['PLAC_ROWS'] = '\n'.join(f'{a} & {b} & {dl(d, "hqml")} & {dl(d, "qml")}\\\\' for a, b, d in [
    ('Merger (main)', 'pre vs post', dict(hqml=h, qml=q)), ('Placebo across batches A--B', '2022Q4--2024Q1 vs 2024Q2--2025Q1', PS), ('Placebo inside batch A', '2022Q4--2023Q2 vs 2023Q4--2024Q1', WB),
    ('Same seasons', '2024Q2, Q4, 2025Q1 vs 2025Q4, 2026Q1, Q2', SE), ('Without 2025Q1', 'pre vs post', N25), ('20\\,km cells', 'pre vs post', R20)])
doc = open(OUT + 'tpl.tex').read()
for _ in range(2):
    for k, v in T.items(): doc = doc.replace(f'@@{k}@@', v)
v2 = open(L + 'paperB_border_v2.tex').read().split('\n'); lines = lambda a, b: '\n'.join(v2[a - 1:b])
NQ = "\\bibitem[National Assembly of Vietnam(2025)]{NQ202} National Assembly of Vietnam. (2025). \\emph{Resolution No.~202/2025/QH15 on the arrangement of provincial-level administrative units}, adopted 12 June 2025. Hanoi."
RS = "\\bibitem[Redding and Sturm(2008)]{ReddingSturm2008} Redding, S. J., \\& Sturm, D. M. (2008). The costs of remoteness: Evidence from German division and reunification. \\emph{American Economic Review}, \\emph{98}(5), 1766--1797. \\url{https://doi.org/10.1257/aer.98.5.1766}"
pool = open(L + 'tpl_jrs/biball.tex').read().split('\n') + [l for l in v2 if l.startswith('\\bibitem')] + [RS, NQ]
key = lambda b: re.search(r'\]\{([^}]+)\}', b).group(1)
def bibfor(text):
    cited = set(k.strip() for grp in re.findall(r'\\cite[pt]?\*?(?:\[[^\]]*\])*\{([^}]*)\}', text) for k in grp.split(',')); keep = {}
    for b in pool:
        if b.startswith('\\bibitem') and key(b) in cited: keep.setdefault(key(b), b)
    miss = cited - set(keep); assert not miss, miss
    return '\\begin{thebibliography}{99}\n' + '\n'.join(sorted(keep.values(), key=lambda l: re.sub(r'[^a-z]', '', l.split(']')[0].lower().replace("\\'", '')))) + '\n\\end{thebibliography}'
doc = doc.replace('@@BIB@@', bibfor(doc)); left = sorted(set(re.findall(r'@@[A-Z0-9_]+@@', doc))); assert not left, left
open(OUT + 'paperB_jrsB.tex', 'w').write(doc)
# ---- Online Supplement
pre = doc.split('\\title{')[0].replace('\\newtheorem{proposition}{Proposition}', '\\newtheorem{theorem}{Theorem}\n\\newtheorem{proposition}{Proposition}').replace(
    'pdftitle={Screening Outcomes for Measuring Administrative Border Frictions after Mergers}', 'pdftitle={Online Supplement}') + '\\renewcommand{\\thesection}{S\\arabic{section}}\\renewcommand{\\thetable}{S\\arabic{table}}\\renewcommand{\\thetheorem}{S\\arabic{theorem}}\n'
fx = J(RB + 'check_norm.json')['pooled_normalisation']; Hq = J(R + 'check_hqml.json')
sup = pre + r"""\title{Online Supplement to ``Screening Outcomes for Measuring Administrative Border Frictions after Mergers: Estimated Spatial Weights, Feasible-Plan Inference and Satellite Night Lights''}
\author{}\date{}
\begin{document}
\maketitle
\section{Where a border weight changes the equilibrium}
Consider $y=\rho Wy+f$ with $W$ row-normalised, $W\ge0$ and $0<\rho<1$, so that $y=\sum_k\rho^kW^kf$. The two results below give the solution exactly when one border carries the factor $\delta$; the case $\delta=1$ is the solution after the border is dissolved.

""" + lines(107, 125) + '\n\n' + lines(129, 139) + '\n\n' + lines(488, 495) + '\n\n' + lines(497, 503) + r"""

\section{Weights by processing batch}
\begin{table}[!htbp]\centering\small
\caption{Comovement weights of model (3) of the main text within each processing batch (hQML; quarters with at least 80\% of cells observed; balanced cells within the batch).}
\begin{tabular}{llrrrr}\toprule
Batch & Quarters & Cells & $\hat\rho$ & $\hat b_{\mathrm D}$ & $\hat b_{\mathrm R}$\\\midrule
""" + '\n'.join(f"{k} & {', '.join(BT[k]['quarters'])} & {BT[k]['cells']} & {f2(BT[k]['hqml']['rho'])} & {f2(BT[k]['hqml']['D'])} & {f2(BT[k]['hqml']['R'])}\\\\" for k in 'ABCD') + r"""\bottomrule
\end{tabular}
\par\smallskip\footnotesize Batch C includes 2025Q2, which the main sample excludes.
\end{table}

\section{Feasible-plan inference by chain}
\begin{table}[!htbp]\centering\small
\caption{Randomisation $p$-value and 95\% set for $\delta$ from each Metropolis--Hastings chain (400 plans) and from the pooled chains.}
\begin{tabular}{lrrr}\toprule
Chain & mean of $\ell$ & $p$ & 95\% set\\\midrule
""" + '\n'.join(f"{c + 1} & {ml[c]:.0f} & {f2(ch[c][0])} & $[{f2(ch[c][1])},{f2(ch[c][2])}]$\\\\" for c in range(5)) + f"\nPooled & {np.mean(ml):.0f} & {f2(p)} & $[{f2(lo)},{f2(hi)}]$\\\\" + r"""\bottomrule
\end{tabular}
\end{table}

\section{A fixed-scale version of the model}
In a fixed-scale version of the model, $\ddot y_q=(\rho_{\mathrm I}A_{\mathrm I}+\rho_{\mathrm D}A_{\mathrm D}+\rho_{\mathrm R}A_{\mathrm R})\ddot y_q+e_q$, where $A$ is the rook matrix row-standardised once, $A_k$ holds its entries for links of type $k$ (I: within a province) and $b_k=\rho_k/\rho_{\mathrm I}$, the rows next to a border do not sum to one. """ + f"With this estimator $\\hat\\delta={f2(fx['full_grid']['delta'])}$ under QML when $A$ is standardised on the full grid, ${f2(fx['in_sample']['delta'])}$ when it is standardised within the sample, and ${f2(Hq['delta'])}$ under hQML (full grid).\n\n\\end{{document}}\n"
sup = sup.replace('Theorem~\\ref{thm:chain}', 'Theorem~S1').replace('Theorem~\\ref{thm:lattice}', 'Theorem~S2')
bad = re.findall(r'\\(?:cite\w*|ref)\{[^}]*\}', sup.split('\\begin{document}')[1]); assert not bad, bad
open(OUT + 'paperB_supplementB.tex', 'w').write(sup)
a = doc.split('\\begin{abstract}')[1].split('\\medskip')[0]; print('built; abstract words ~', len(re.sub(r'\$[^$]*\$', 'X', a).split()), {k: T[k] for k in ('DH', 'RI_P', 'DLO', 'DHI', 'MDE3', 'CAP', 'PV_PCT', 'BR_LO', 'BR_HI', 'BD_LO', 'BD_HI', 'DK_H', 'PQ_BD', 'PQ_BR', 'VPRE', 'PCH_MIN', 'PCH_MAX', 'LO_MIN', 'LO_MAX')})
