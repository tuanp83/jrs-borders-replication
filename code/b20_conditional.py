"""Paper B (JRS): inference conditional on features of the actual plan, and Rambachan-Roth style sets.
(1) Conditional plan sets: feasible plans (b12) whose internalised links (b17 definition) lie at or above the 85th percentile of the plan
    distribution, and plans whose groups all lie within the actual plan's range of group area and group population (GSO yearbook, 2023:
    dientich, danso of the old provinces). For each subset: p-value and test-inversion 95% set for log delta (QML and hQML draws of b13).
(2) Relative-magnitude sets (Rambachan and Roth 2023): the post-reform deviation from parallel evolution is at most M times the
    pre-reform deviation, measured by the placebo log delta (b10 'presplit' / 'presplit_hq'); the set is
    [log delta_hat - M |placebo| - q97.5, log delta_hat + M |placebo| - q2.5], q from the feasible-plan distribution, M in {0, 0.5, 1}.
Output ../results/conditional.json"""
import json, collections, os, sys, glob, numpy as np, pandas as pd
sys.path.insert(0, '.')
from prov_codes import ORDER
P = json.load(open('../results/plans.json'))
d = pd.read_csv('../data/gso/province_area_pop_2023.csv').rename(columns={'area_km2': 'dientich', 'population_thousand': 'danso'}).set_index('id')
area = {ORDER[int(i) - 1]: float(d.loc[i, 'dientich']) for i in d.index}; pop = {ORDER[int(i) - 1]: float(d.loc[i, 'danso']) for i in d.index}
gsum = lambda grp, v: sum(v[p] for p in grp)
aA = [gsum(g, area) for g in P['actual']]; aP = [gsum(g, pop) for g in P['actual']]
lo_a, hi_a, lo_p, hi_p = min(aA), max(aA), min(aP), max(aP)
in_ap = np.array([all(lo_a <= gsum(g, area) <= hi_a and lo_p <= gsum(g, pop) <= hi_p for g in pl) for pl in P['plans']])
# internalised links per plan (same as b17)
exec(open('b17_plan_value.py').read().split("va = value(P['actual'])")[0].split("P = json.load(open('../results/plans.json'))")[0])
def value(groups):
    gid = {p: g for g, grp in enumerate(groups) for p in grp}
    return sum(cnt[k] for k in cnt if k[0] in gid and k[1] in gid and gid[k[0]] == gid[k[1]])
links = np.array([value(pl) for pl in P['plans']]); hi_links = links >= np.quantile(links, 0.85)
out = dict(area_range=[lo_a, hi_a], pop_range=[lo_p, hi_p], n_area_pop=int(in_ap.sum()), n_links85=int(hi_links.sum()), n_both=int((in_ap & hi_links).sum()))
for est in ('qml', 'hqml'):
    act = json.load(open(f'../results/planri_{est}_actual.json'))['actual']; la = act['log_delta']
    draws = sum((json.load(open(f))['draws'] for f in sorted(glob.glob(f'../results/planri_{est}_[0-9]*_[0-9]*.json'), key=lambda f: int(f.split('_')[-2]))), [])
    ld = np.array([x['log_delta'] if x['log_delta'] is not None else np.nan for x in draws]); assert len(ld) == len(P['plans'])
    res = {}
    for nm, sel in (('all', np.ones(len(ld), bool)), ('links85', hi_links), ('area_pop', in_ap), ('both', in_ap & hi_links)):
        x = ld[sel & np.isfinite(ld)]
        if len(x) < 40: res[nm] = dict(n=int(len(x))); continue
        q = lambda a: float(np.quantile(x, a))
        res[nm] = dict(n=int(len(x)), p=float(np.mean(np.abs(x - np.median(x)) >= abs(la - np.median(x)))), ci=[float(np.exp(la - q(0.975))), float(np.exp(la - q(0.025)))], sd=float(x.std()))
    pl = json.load(open('../results/check_presplit' + ('_hq' if est == 'hqml' else '') + '.json')); dev = abs(np.log(pl['delta']))
    x = ld[np.isfinite(ld)]; q = lambda a: float(np.quantile(x, a))
    rr = {str(M): [float(np.exp(la - M * dev - q(0.975))), float(np.exp(la + M * dev - q(0.025)))] for M in (0.0, 0.5, 1.0)}
    out[est] = dict(actual_log_delta=la, subsets=res, placebo_log_delta=float(np.log(pl['delta'])), rr_sets=rr)
json.dump(out, open('../results/conditional.json', 'w'), indent=1); print(json.dumps(out, indent=1))
