"""Paper B, Journal of Regional Science version: latex/jrs/paperB_jrs.tex from latex/tpl_jrs/*.tex, all numbers from ../results/*.json.
Re-uses the token computations of fill_B_jors.py (executed up to its document assembly) and adds the JRS-specific results."""
import json, glob, math, re, os, numpy as np
src = open('fill_B_jors.py').read().split('# ---------- main document ----------')[0]
exec(src)   # defines R, L, J, f2, f3, mm, tx, T (JORS tokens), S, PV, M, s, H, ...
OUT = L + 'jrs/'; os.makedirs(OUT, exist_ok=True); TP = L + 'tpl_jrs/'
def ri(est, tag='', pl='plans'):
    act = J(f'planri_{est}{tag}_actual.json')['actual']; la = act['log_delta']
    fs = [f for f in glob.glob(R + f'planri_{est}{tag}' + ('' if pl == 'plans' else '_' + pl) + '_[0-9]*_[0-9]*.json')]
    ld = np.array([d['log_delta'] for f in fs for d in json.load(open(f))['draws'] if d['log_delta'] is not None])
    q = lambda a: float(np.quantile(ld, a))
    return dict(n=len(ld), delta=math.exp(la), p=float(np.mean(np.abs(ld - np.median(ld)) >= abs(la - np.median(ld)))), lo=math.exp(la - q(0.975)), hi=math.exp(la - q(0.025)), sd=float(ld.std()))
# batch table
Bt = J('check_batch.json')['batches']; rows = []; bRs = []
for lab, v in Bt.items():
    if 'cells' not in v: continue
    rows.append(f"{lab} & {', '.join(v['quarters'])} & {v['cells']:,} & {f2(v['bD'])} & {f2(v['bR'])} & {f2(v['bD_h'])} & {f2(v['bR_h'])}\\\\".replace(',', '{,}', 0)); bRs.append(v['bR'])
T['BATCH_ROWS'] = '\n'.join(r.replace(f"{v['cells']:,}", f"{v['cells']:,}".replace(',', '{,}')) for r, v in zip(rows, [v for v in Bt.values() if 'cells' in v]))
T.update(BR_MIN=f2(min(bRs)), BR_MAX=f2(max(bRs)))
# comovement table with hQML rows
Hq = J('check_hqml.json'); SH = J('planri_summary_hqml.json')
hrow = lambda lab, r: f"{lab} & {f3(r['I'])} & {f3(r['D'])} & {f3(r['R'])} & {f3(r['D'] / r['I'])} & {f3(r['R'] / r['I'])}\\\\"
T['SAR_ROWS_JRS'] = '\n'.join([
    'hQML (main) & ' + hrow('Pre-reform', Hq['rho_pre']), ' & ' + hrow('Post-reform', Hq['rho_post']),
    f"\\multicolumn{{7}}{{l}}{{\\quad $\\hat\\delta={T['HQ_D']}$; feasible-plan $p={T['HQ_P']}$; 95\\% set $[{T['HQ_DLO']},{T['HQ_DHI']}]$}}\\\\\\addlinespace",
    'QML & ' + T['SAR_ROWS'].split('\n')[0], ' & ' + T['SAR_ROWS'].split('\n')[1],
    f"\\multicolumn{{7}}{{l}}{{\\quad $\\hat\\delta={T['RI_DHAT']}$; feasible-plan $p={T['RI_P']}$; 95\\% set $[{T['RI_DLO']},{T['RI_DHI']}]$}}\\\\"])
# conditional and MCMC inference
C = J('conditional.json'); T.update(C_N85=str(C['n_links85']), C_NAP=str(C['n_area_pop']), C_NBOTH=str(C['n_both']))
mc = ri('qml', pl='plans_mcmc') if glob.glob(R + 'planri_qml_plans_mcmc_*.json') else None
def cell(d): return f"{d['n']:,} & {f2(d['p'])} & $[{f2(d['lo'] if 'lo' in d else d['ci'][0])},{f2(d['hi'] if 'hi' in d else d['ci'][1])}]$".replace(',', '{,}', 1)
cq, ch = C['qml']['subsets'], C['hqml']['subsets']
inf = [('Greedy sampler, all plans', cell(cq['all']), cell(ch['all'])), ('Internalised links $\\ge$ 85th percentile', cell(cq['links85']), cell(ch['links85'])),
       ('Group area and population within the actual range', cell(cq['area_pop']), cell(ch['area_pop']))]
if mc: inf.append(('Metropolis--Hastings swap chain (local)', cell(mc), '-- & -- & --'))
T['INFER_ROWS'] = '\n'.join(f'{a} & {b} & {c}\\\\' for a, b, c in inf)
Pg = J('plans.json'); Pm = J('plans_mcmc.json')
share = lambda P_: 100 * sum(1 for pl in P_['plans'] for g in pl if g in P_['actual']) / (len(P_['plans']) * len(P_['actual']))
T.update(GR_SHARE=f'{share(Pg):.0f}', MC_SHARE=f'{share(Pm):.0f}')
# placebos and relative-magnitude sets
T.update(PSH_D=f2(J('check_presplit_hq.json')['delta']), WB_D=f2(J('check_wbatch.json')['delta']), WBH_D=f2(J('check_wbatch_hq.json')['delta']))
rr = lambda e: '; '.join(f"$[{f2(v[0])},{f2(v[1])}]$ for $M={k.rstrip('0').rstrip('.') if k != '0.0' else '0'}$" for k, v in C[e]['rr_sets'].items())
T['RR_TEXT'] = f"{rr('hqml')} (hQML), and {rr('qml')} (QML)"
# positive control at 5 and 20 km
N5 = J('check_national_border_lit0.0.json'); N20 = J('check_national_border20_lit0.0.json'); NL = J('check_national_border_lit0.5.json')
T.update(N20_LAO=f2(N20['b_pre']['N_LAO']), N20_KHM=f2(N20['b_pre']['N_KHM']), N20_CHN=f2(N20['b_pre']['N_CHN']), N20_R=f2(N20['b_pre']['R']),
         LIT_LINKS=str(sum(NL['links'][k] for k in ('N_LAO', 'N_KHM', 'N_CHN'))))
pl_ = [('Dissolved provincial border', 'D'), ('Retained provincial border', 'R'), ('Vietnam--Laos', 'N_LAO'), ('Vietnam--Cambodia', 'N_KHM'), ('Vietnam--China', 'N_CHN'), ('Both cells abroad', 'F')]
T['POS_ROWS'] = '\n'.join(f"{a} & {f2(N5['b_pre'][k])} ({N5['links'][k]}) & {f2(N20['b_pre'][k])} ({N20['links'][k]})\\\\" for a, k in pl_)
d20h, d20q = ri('hqml', '_20km'), ri('qml', '_20km')
T.update(D20_H=f2(d20h['delta']), D20_HP=f2(d20h['p']), D20_HLO=f2(d20h['lo']), D20_HHI=f2(d20h['hi']), D20_Q=f2(d20q['delta']), D20_QP=f2(d20q['p']))
# heterogeneity
hr = []
for e in ('hqml', 'qml'):
    if os.path.exists(R + f'check_het_{e}.json'): Hh = J(f'check_het_{e}.json')['het']
    else:   # still running: read the splits finished so far from the log
        import ast; Hh = {l.split(' ', 1)[0]: ast.literal_eval(l.split(' ', 1)[1]) for l in open(R + f'log_het_{e}.txt') if l.startswith(('three_vs_two', 'lit_vs_dark'))}
    for nm, lab in (('three_vs_two', 'three vs two provinces'), ('lit_vs_dark', 'lit vs dark segments')):
        if nm not in Hh: continue
        v = Hh[nm]; hr.append(f"{'hQML' if e == 'hqml' else 'QML'} & {lab} & {v['n_a']} / {v['n_b']} & {f2(v['delta_a'])} & {f2(v['delta_b'])} & {f2(v['p_diff'])}\\\\")
    if 'three_vs_two' in Hh: T['HET_NPERM'] = str(Hh['three_vs_two']['nperm'])
T['HET_ROWS'] = '\n'.join(hr)
# monitoring
T.update(HQ_SD=f3(SH['null_logdelta_sd']), MDE3H=str(round(100 * (math.exp(2.80 * SH['null_logdelta_sd']) - 1))))
for k in (3, 5, 8): T[f'NO2_SD{k}'] = f3(J(f'check_fake_no2_post{k}.json')['sd_log_fake'])
# diagnostics: add the within-batch placebo row
T['DIAG_ROWS'] = T['DIAG_ROWS'].replace('\\\\\nSame seasons', f"\\\\\nPlacebo reform inside processing batch A & 2022Q4--2023Q2 vs 2023Q4--2024Q1 & $\\hat\\delta={T['WB_D']}$ (hQML {T['WBH_D']})\\\\\nSame seasons", 1)
# blocks
app = open(TP + 'appendix.tex').read(); app = re.sub(r'\\begin\{proof\}\[Proof of Proposition~\\ref\{prop:whereid\}\].*?\\end\{proof\}\n?', '', app, flags=re.S)
T['MODEL'] = open(TP + 'model.tex').read(); T['APPENDIX'] = app
doc = open(TP + 'paperB_jrs_tpl.tex').read()
for _ in range(3):
    for k, v in T.items(): doc = doc.replace(f'@@{k}@@', v)
cited = set(k.strip() for grp in re.findall(r'\\cite[pt]?\*?(?:\[[^\]]*\])?\{([^}]*)\}', doc) for k in grp.split(','))
pool = open(TP + 'biball.tex').read().split('\n'); keep = [b for b in pool if re.search(r'\]\{([^}]+)\}', b).group(1) in cited]
miss = cited - {re.search(r'\]\{([^}]+)\}', b).group(1) for b in keep}; assert not miss, miss
keep.sort(key=lambda l: re.sub(r'[^a-z]', '', l.split(']')[0].lower().replace("\\'", '')))
doc = doc.replace('@@BIB@@', '\\begin{thebibliography}{99}\n' + '\n'.join(keep) + '\n\\end{thebibliography}')
left = sorted(set(re.findall(r'@@[A-Z0-9_]+@@', doc))); assert not left, left
assert '\\pending{' not in doc and '[PENDING' not in doc, 'pending text left'
open(OUT + 'paperB_jrs.tex', 'w').write(doc)
a = doc.split('\\begin{abstract}')[1].split('\\medskip')[0]; print('JRS built; abstract words ~', len(re.sub(r'\$[^$]*\$', 'X', a).split()), '| hQML', T['HQ_D'], T['HQ_DLO'], T['HQ_DHI'])
