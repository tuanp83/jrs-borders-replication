"""Paper B, direction B: diagnostics of b10_checks.py re-run with the row-normalised estimator (bB1_norm.py), hQML (main) and QML.
Checks: batch (weights within each processing batch), presplit (placebo reform with the main structure, 5 vs 3 pre quarters),
wbatch (placebo inside batch A), season (same seasons, 3 vs 3), no25q1, trend (cell-specific linear trends), district (internal links split
into same district Is / other district of the same old province Ic; Ic is a non-internal type, base = Is), national (positive control on the
border panel: PANEL=.../grid005_border or grid02_border), reform (main reform estimate on another panel, e.g. 20 km), loo (leave one new
province out), selection (share of cells kept in the balanced sample by link type).
Usage: [PANEL=... TAG=...] python3 bB7_checks_norm.py <check>  -> ../results/B/norm_<check><TAG>.json"""
import sys, os, json, collections, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
check = _check = sys.argv[1]
src = open('b10_checks.py').read(); sys.argv = ['b10_checks.py', 'none', '0.5', '0.0']
exec(src.split("qi = {q: k for k, q in enumerate(Q)}")[0])
check = _check
qi = {q: k for k, q in enumerate(Q)}
from bB1_norm import make_fit_norm, log_delta
from prov_codes import OLD2NEW
fit_norm = make_fit_norm(n, L, Y, within, litv, detrend)
TAG = os.environ.get('TAG', ''); out = dict(check=check, tag=TAG)


def both(T0, T1, cells, typer=std_typer, types=('D', 'R'), trend=False):
    r = {}
    for est, het in (('hqml', True), ('qml', False)):
        f0 = fit_norm(T0, cells, typer, list(types), hetero=het, trend=trend); f1 = fit_norm(T1, cells, typer, list(types), hetero=het, trend=trend)
        r[est] = dict(pre=dict(rho=f0['rho'], **f0['b']), post=dict(rho=f1['rho'], **f1['b']), links=f0['links'], cells=f0['m'])
        if 'D' in types and 'R' in types: r[est]['log_delta'] = log_delta(f0, f1); r[est]['delta'] = float(np.exp(r[est]['log_delta']))
    return r


if check == 'batch':
    BATCH = {'A': ['2022Q4', '2023Q1', '2023Q2', '2023Q3', '2023Q4', '2024Q1'], 'B': ['2024Q2', '2024Q3', '2024Q4'],
             'C': ['2025Q1', '2025Q2', '2025Q3', '2025Q4'], 'D': ['2026Q1', '2026Q2', '2026Q3']}
    for lab, qs in BATCH.items():
        Tb = [qi[q] for q in qs if q in qi and covq[qi[q]] >= COVMIN]
        if len(Tb) < 2: out[lab] = dict(quarters=[Q[k] for k in Tb], note='fewer than two quarters'); continue
        cells = cells_for([Tb]); res = {}
        for est, het in (('hqml', True), ('qml', False)):
            f = fit_norm(Tb, cells, std_typer, ['D', 'R'], hetero=het); res[est] = dict(rho=f['rho'], **f['b'])
        out[lab] = dict(quarters=[Q[k] for k in Tb], cells=int(len(cells)), **res); print(lab, out[lab], flush=True)
elif check in ('presplit', 'wbatch', 'season', 'no25q1', 'trend'):
    if check == 'presplit': T0, T1 = preS[:5], preS[5:]
    elif check == 'wbatch': T0, T1 = [qi[q] for q in ('2022Q4', '2023Q1', '2023Q2')], [qi[q] for q in ('2023Q4', '2024Q1')]
    elif check == 'season': T0, T1 = [qi[q] for q in ('2024Q2', '2024Q4', '2025Q1')], [qi[q] for q in ('2025Q4', '2026Q1', '2026Q2')]
    elif check == 'no25q1': T0, T1 = [k for k in preS if Q[k] != '2025Q1'], postS
    else: T0, T1 = preS, postS
    cells = cells_for([T0, T1]); out.update(pre=[Q[k] for k in T0], post=[Q[k] for k in T1], **both(T0, T1, cells, trend=check == 'trend'))
elif check == 'district':
    cells = cells_for([preS, postS])
    typer = lambda i, j, t, s: ('I' if dist_[i] == dist_[j] else 'Ic') if t == 'I' else t
    out.update(both(preS, postS, cells, typer, ('Ic', 'D', 'R')))
    for est in ('hqml', 'qml'): out[est]['delta_district'] = out[est]['pre']['Ic'] / out[est]['post']['Ic']
elif check == 'national':
    FOR = ('LAO', 'KHM', 'CHN')
    def typer(i, j, t, s):
        fi, fj = old[i] in FOR, old[j] in FOR
        if fi and fj: return 'F'
        if fi or fj: return 'N_' + (old[i] if fi else old[j])
        return t
    cells = cells_for([preS, postS]); out.update(cells_foreign=int(sum(old[k] in FOR for k in cells)), **both(preS, postS, cells, typer, ('D', 'R', 'F', 'N_LAO', 'N_KHM', 'N_CHN')))
elif check == 'reform':
    cells = cells_for([preS, postS]); out.update(pre=[Q[k] for k in preS], post=[Q[k] for k in postS], **both(preS, postS, cells))
elif check == 'loo':
    merged = sorted({OLD2NEW[o] for o in OLD2NEW if sum(OLD2NEW[x] == OLD2NEW[o] for x in OLD2NEW) > 1}); res = {}
    for p in merged:
        cells = cells_for([preS, postS], extra=(new != p)); f0 = fit_norm(preS, cells, std_typer, ['D', 'R']); f1 = fit_norm(postS, cells, std_typer, ['D', 'R'])
        res[p] = float(np.exp(log_delta(f0, f1))); print(p, round(res[p], 3), flush=True)
    out.update(hqml_loo=res, delta_min=min(res.values()), delta_max=max(res.values()))
elif check == 'selection':
    keep = np.zeros(n, bool); keep[cells_for([preS, postS])] = True; cnt = collections.defaultdict(lambda: [0, 0])
    for i, j, t, s in L:
        cnt[t][0] += 1; cnt[t][1] += int(keep[i] and keep[j])
    out.update(cells_total=int(n), cells_kept=int(keep.sum()), links={t: dict(total=a, kept=b, share=b / a) for t, (a, b) in cnt.items()})
os.makedirs('../results/B', exist_ok=True)
json.dump(out, open(f'../results/B/norm_{check}{TAG}.json', 'w'), indent=1, default=float)
print(json.dumps({k: v for k, v in out.items() if k not in ('hqml_loo',)}, default=lambda x: round(float(x), 3))[:1500], flush=True)
