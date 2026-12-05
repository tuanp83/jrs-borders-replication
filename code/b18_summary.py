"""Paper B (JORS): pool the feasible-plan randomisation (b13_plan_ri.py) and the balance check over plans.
Null distribution: the statistic under the 2,000 feasible plans. Two-sided p-values: share of plans with |stat - median| >= |actual - median|.
Confidence set for log delta by test inversion under a shift model: {log delta_0 : log delta_hat - log delta_0 lies between the 2.5% and
97.5% quantiles of the null draws}, i.e. [log delta_hat - q97.5, log delta_hat - q2.5]; one-sided lower bound uses q95.
(b15_shift.py checks the shift model by simulation.) Bounds on the increase in the weight of dissolved links: 1/delta_L - 1.
Balance: segment characteristics of b8_balance.py, dissolved minus retained means, actual plan against the plan distribution.
Usage: python3 b18_summary.py [qml|hqml] -> ../results/planri_summary[_hqml].json"""
import sys, glob, json, os, numpy as np
EST = sys.argv[1] if len(sys.argv) > 1 else 'qml'
act = json.load(open(f'../results/planri_{EST}_actual.json'))['actual']
draws = sum((json.load(open(f))['draws'] for f in sorted(glob.glob(f'../results/planri_{EST}_[0-9]*_[0-9]*.json'))), [])
ld = np.array([d['log_delta'] for d in draws if d['log_delta'] is not None]); did = np.array([d['did_rho'] for d in draws])
la, da = act['log_delta'], act['did_rho']
p2 = lambda x, a: float(np.mean(np.abs(x - np.median(x)) >= abs(a - np.median(x))))
q = lambda p: float(np.quantile(ld, p))
lo, hi = la - q(0.975), la - q(0.025); lo1 = la - q(0.95)
out = dict(estimator=EST, n_plans=len(draws), n_logdelta_defined=int(len(ld)), actual_log_delta=la, actual_delta=float(np.exp(la)), actual_did_rho=da,
           null_logdelta_median=float(np.median(ld)), null_logdelta_sd=float(ld.std()), null_did_sd=float(did.std()),
           p_logdelta=p2(ld, la), p_did=p2(did, da), share_null_logdelta_ge_actual=float(np.mean(ld >= la)),
           logdelta_ci95=[lo, hi], delta_ci95=[float(np.exp(lo)), float(np.exp(hi))], delta_lower95_onesided=float(np.exp(lo1)),
           max_increase_two_sided=float(np.exp(-lo) - 1), max_increase_one_sided=float(np.exp(-lo1) - 1),
           p_one_sided_delta_lt_1=float(np.mean(ld <= la)))   # H0 delta = 1 against delta < 1: small log delta_hat is evidence against H0
# balance over plans
if EST == 'qml':
    src = open('b8_balance.py').read().split("T = pd.DataFrame(rowsout)")[0]
    exec(src); import pandas as pd
    Tb = pd.DataFrame(rowsout); Tb['key'] = list(seg.key); P = json.load(open('../results/plans.json'))
    def lab(groups):
        gid = {p: g for g, grp in enumerate(groups) for p in grp}; return np.array([k[0] in gid and k[1] in gid and gid[k[0]] == gid[k[1]] for k in Tb.key])
    bal = {}
    for v in ['length_km', 'links', 'log_light', 'lit_share', 'no2']:
        y = Tb[v].values; ok = np.isfinite(y)
        diff = lambda L_: float(y[ok & L_].mean() - y[ok & ~L_].mean())
        a_ = diff(lab(P['actual'])); dist = np.array([diff(lab(pl)) for pl in P['plans']])
        bal[v] = dict(actual_diff=a_, plans_mean=float(dist.mean()), plans_sd=float(dist.std()), p_two_sided=p2(dist, a_), percentile=float(np.mean(dist <= a_)))
    out['balance_plans'] = bal
fn = '../results/planri_summary' + ('' if EST == 'qml' else '_' + EST) + '.json'
json.dump(out, open(fn, 'w'), indent=1); print(json.dumps({k: v for k, v in out.items() if k != 'balance_plans'}, indent=1)); print(json.dumps(out.get('balance_plans', {}), indent=1))
