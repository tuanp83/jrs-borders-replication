"""Paper B: balance of observed segment characteristics between dissolved and retained provincial border segments (assumption I3).
Segments: pairs of adjacent old provinces (segments.csv, b1_segments.py). Characteristics: length (km); number of rook links between 0.05-degree
night-light cells across the segment; pre-reform (2023Q1-2025Q1 complete months) mean log(radiance + 0.5) and share of cells with mean radiance
> 0.5 among the cells on the two sides of the segment; pre-reform (2019-2024) mean tropospheric NO2 (1e15 molec cm^-2) of 0.1-degree cells
on the two sides. Differences: dissolved minus retained means; p-values from 5,000 permutations of the dissolved label across segments.
Output ../results/balance.json and printed table."""
import os, json, datetime as dt, numpy as np, pandas as pd
from prov_codes import OLD2NEW
seg = pd.read_csv('../results/segments.csv'); seg['key'] = [tuple(sorted((a, b))) for a, b in zip(seg.prov_a, seg.prov_b)]
def cross_cells(path):
    Z = np.load(os.path.expanduser(path), allow_pickle=True); old = Z['old']; rows, cols = Z['grid_rows'], Z['grid_cols']
    idx = {(a, b): i for i, (a, b) in enumerate(zip(rows, cols))}; cells = {}; links = {}
    for i, (a, b) in enumerate(zip(rows, cols)):
        for da, db in ((0, 1), (1, 0)):
            j = idx.get((a + da, b + db))
            if j is not None and old[i] != old[j]:
                k = tuple(sorted((old[i], old[j]))); cells.setdefault(k, set()).update((i, j)); links[k] = links.get(k, 0) + 1
    return Z, cells, links
Z, cellsL, linksL = cross_cells('../data/VIIRS_BlackMarble/grid005/panel.npz')
months = [str(m) for m in Z['months']]; prod = [str(p) for p in Z['prod']]
def ym(d7): d = dt.date(int(d7[:4]), 1, 1) + dt.timedelta(int(d7[4:]) - 1); return d.year, d.month
def mend(y, m): return dt.date(y + (m == 12), m % 12 + 1, 1) - dt.timedelta(1)
pre = [t for t, (mo, pr) in enumerate(zip(months, prod)) if pr and (dt.date(int(pr[:4]), 1, 1) + dt.timedelta(int(pr[4:]) - 1)) > mend(*ym(mo))
       and (2023, 1) <= ym(mo) <= (2025, 3)]
r = Z['rad_q0'][pre].astype(float); r[Z['share_q0'][pre] < 0.3] = np.nan
with np.errstate(all='ignore'): lv = np.nanmean(np.log(r + 0.5), 0); lit = np.nanmean(r, 0) > 0.5
N, cellsN, _ = cross_cells('../data/TROPOMI_NO2/grid01/panel.npz')
nm = [str(m) for m in N['months']]; tn = [t for t, m in enumerate(nm) if 2019 <= int(m[:4]) <= 2024]
x = N['rad_q0'][tn].astype(float); x[N['share_q0'][tn] < 1] = np.nan
with np.errstate(all='ignore'): no2 = np.nanmean(x, 0)
rowsout = []
for _, s in seg.iterrows():
    cL = sorted(cellsL.get(s.key, [])); cN = sorted(cellsN.get(s.key, []))
    rowsout.append(dict(dissolved=bool(s.dissolved), length_km=s.length_km, links=linksL.get(s.key, 0),
                        log_light=np.nanmean(lv[cL]) if cL else np.nan, lit_share=np.mean(lit[cL]) if cL else np.nan,
                        no2=np.nanmean(no2[cN]) if cN else np.nan))
T = pd.DataFrame(rowsout); rng = np.random.default_rng(3); out = {}
print(f"segments: dissolved {T.dissolved.sum()}, retained {(~T.dissolved).sum()}")
for v in ['length_km', 'links', 'log_light', 'lit_share', 'no2']:
    d = T[[v, 'dissolved']].dropna(); y = d[v].values; lab = d.dissolved.values
    obs = y[lab].mean() - y[~lab].mean(); perm = np.array([(lambda p: y[p].mean() - y[~p].mean())(rng.permutation(lab)) for _ in range(5000)])
    out[v] = dict(mean_dissolved=float(y[lab].mean()), mean_retained=float(y[~lab].mean()), diff=float(obs), p=float(np.mean(np.abs(perm) >= abs(obs))),
                  n_dissolved=int(lab.sum()), n_retained=int((~lab).sum()))
    print(f"{v:10s} D {y[lab].mean():8.3f}  R {y[~lab].mean():8.3f}  diff {obs:+8.3f}  p {out[v]['p']:.3f}  (n {lab.sum()}/{(~lab).sum()})")
json.dump(out, open('../results/balance.json', 'w'), indent=1)
