"""Paper B (JORS), decision analysis: how much cross-border interaction does a merger plan internalise?
For a plan, the internalised interaction is the number of rook links between 0.05-degree cells of two old provinces placed in the same new
province, in total and weighted by pre-reform mean radiance of the two cells (sqrt of the product; lit links count more). The actual plan
is compared with the 2,000 feasible plans of b12_plans.py (rank and percentile). Bound on the gain: if removing a border multiplies the
weight of an internalised link by 1/delta, the increase in cross-border comovement weight is at most (1/delta_L - 1) times the
internalised weight, with delta_L the lower confidence bound of delta (read from ../results/planri_summary.json when available).
Output ../results/plan_value.json"""
import os, json, collections, numpy as np, datetime as dt
Z = np.load(os.path.expanduser('../data/VIIRS_BlackMarble/grid005/panel.npz'), allow_pickle=True)
old = Z['old']; rows, cols = Z['grid_rows'], Z['grid_cols']; idx = {(a, b): i for i, (a, b) in enumerate(zip(rows, cols))}
rad = Z['rad_q0']; months = [str(m) for m in Z['months']]
def ym(d7): d = dt.date(int(d7[:4]), 1, 1) + dt.timedelta(int(d7[4:]) - 1); return d.year, d.month
pre = [t for t, mo in enumerate(months) if (2022, 11) <= ym(mo) <= (2025, 3)]
with np.errstate(all='ignore'): lv = np.nanmean(rad[pre], 0)
lv = np.nan_to_num(lv)
cnt = collections.Counter(); wsum = collections.Counter()
for i, (a, b) in enumerate(zip(rows, cols)):
    for da, db in ((0, 1), (1, 0)):
        j = idx.get((a + da, b + db))
        if j is None or old[i] == old[j]: continue
        k = tuple(sorted((old[i], old[j]))); cnt[k] += 1; wsum[k] += float(np.sqrt(max(lv[i], 0) * max(lv[j], 0)))
P = json.load(open('../results/plans.json'))
def value(groups):
    gid = {p: g for g, grp in enumerate(groups) for p in grp}
    inside = [k for k in cnt if k[0] in gid and k[1] in gid and gid[k[0]] == gid[k[1]]]
    return sum(cnt[k] for k in inside), sum(wsum[k] for k in inside)
va = value(P['actual']); vs = np.array([value(pl) for pl in P['plans']])
out = dict(actual_links=va[0], actual_lit_weight=va[1], total_cross_links=sum(cnt.values()), total_cross_lit_weight=sum(wsum.values()),
           plans_links_mean=float(vs[:, 0].mean()), plans_links_p05=float(np.quantile(vs[:, 0], 0.05)), plans_links_p95=float(np.quantile(vs[:, 0], 0.95)),
           actual_links_percentile=float(np.mean(vs[:, 0] <= va[0])), plans_lit_mean=float(vs[:, 1].mean()),
           actual_lit_percentile=float(np.mean(vs[:, 1] <= va[1])), plans_links_max=float(vs[:, 0].max()), plans_lit_max=float(vs[:, 1].max()))
if os.path.exists('../results/planri_summary.json'):
    S = json.load(open('../results/planri_summary.json')); dL = S['delta_ci95'][0]
    out.update(delta_L=dL, gain_bound_links=(1 / dL - 1) * va[0], gain_bound_share_of_cross=(1 / dL - 1) * va[0] / sum(cnt.values()))
json.dump(out, open('../results/plan_value.json', 'w'), indent=1); print(json.dumps(out, indent=1))
