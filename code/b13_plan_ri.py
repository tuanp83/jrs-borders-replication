"""Paper B (JORS): randomisation inference over feasible merger plans (b12_plans.py).
For each plan, cross-border links are relabelled: D if the two old provinces are in the same group of the plan, R otherwise; internal links
unchanged. The type-level estimator of b10_checks.py (QML, main specification: quality-0 night lights, quarters with >= 80% cell coverage,
balanced cells) is re-run in both periods. Statistics: log delta (paper convention, defined when all four b's are positive) and the
difference-in-differences in comovement weights, (rho_D1 - rho_D0) - (rho_R1 - rho_R0), defined for every plan.
Usage: python3 b13_plan_ri.py <first plan> <last plan, exclusive> [estimator: qml|hqml]  -> ../results/planri_<est>_<first>_<last>.json
       python3 b13_plan_ri.py actual 0 [qml|hqml]"""
import sys, os, json, numpy as np
a0, a1 = sys.argv[1], int(sys.argv[2]); EST = sys.argv[3] if len(sys.argv) > 3 else 'qml'
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'b10_checks.py')).read()
sys.argv = ['b10_checks.py', 'none', '0.5', '0.0']
exec(src.split("qi = {q: k for k, q in enumerate(Q)}")[0])
FIT = fit_hqml if EST == 'hqml' else fit
PL = os.environ.get('PLANS', 'plans'); P = json.load(open(f'../results/{PL}.json')); cells = cells_for([preS, postS])
def stats(groups):
    gid = {p: k for k, g in enumerate(groups) for p in g}
    Dset = {s for s in {l[3] for l in L if l[3] is not None} if s[0] in gid and s[1] in gid and gid[s[0]] == gid[s[1]]}
    typer = lambda i, j, t, s: t if t == 'I' else ('D' if s in Dset else 'R')
    r0 = FIT(preS, cells, typer, 'IDR')[0]; r1 = FIT(postS, cells, typer, 'IDR')[0]; d = delta_from(r0, r1)
    return dict(rho_pre=r0, rho_post=r1, log_delta=None if d['delta'] is None else float(np.log(d['delta'])),
                did_rho=float((r1['D'] - r0['D']) - (r1['R'] - r0['R'])), n_D_segments=len(Dset))
if a0 == 'actual':
    out = dict(actual=stats(P['actual'])); fn = f'../results/planri_{EST}' + os.environ.get('TAG', '') + '_actual.json'
else:
    a0 = int(a0); out = dict(first=a0, last=a1, draws=[stats(pl) for pl in P['plans'][a0:a1]]); fn = f'../results/planri_{EST}' + os.environ.get('TAG', '') + ('' if PL == 'plans' else '_' + PL) + f'_{a0}_{a1}.json'
json.dump(out, open(fn, 'w'), default=float); print('saved', fn)
