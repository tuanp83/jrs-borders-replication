"""Paper B, positive control (reviewer M3.1): night-light panel with the Vietnamese cells of b3_grid.py plus the land cells of Laos,
Cambodia and China within three cells (Chebyshev distance on the 0.05-degree grid) of a Vietnamese cell. Country of a foreign cell =
Natural Earth 1:10m admin-0 polygon (v5.1.2) containing the cell centre; cells in no country polygon (sea) are dropped.
Foreign cells get old = new = country code (LAO, KHM, CHN). Monthly values exactly as in b3_grid.py (quality-0 and quality-0/2 versions).
Output ../data/VIIRS_BlackMarble/grid005_border/panel.npz (same layout as grid005/panel.npz)."""
import os, glob, re, json, numpy as np, h5py
from shapely.geometry import shape, Point
from shapely.prepared import prep
SRC = os.path.expanduser('../data/VIIRS_BlackMarble/VNP46A3/'); OUT = os.path.expanduser('../data/VIIRS_BlackMarble/grid005_border/'); os.makedirs(OUT, exist_ok=True)
Z = dict(np.load(os.path.expanduser('../data/VIIRS_BlackMarble/grid005/panel.npz'), allow_pickle=True))
B = 12; RES = 15 / 3600.0; nc = 2400 // B
lon_c = 100 + (np.arange(nc) + 0.5) * B * RES; lat_c = 30 - (np.arange(7200 // B) + 0.5) * B * RES
keep_rows = np.where((lat_c > 8.0) & (lat_c < 24.0))[0]; lat_k = lat_c[keep_rows]
vn = set(zip(Z['grid_rows'].tolist(), Z['grid_cols'].tolist()))
cand = set()
for (r, c) in vn:
    for dr in range(-3, 4):
        for dc in range(-3, 4):
            q = (r + dr, c + dc)
            if q not in vn and 0 <= q[0] < len(keep_rows) and 0 <= q[1] < nc: cand.add(q)
NE = json.load(open(os.path.expanduser('../data/NaturalEarth/ne_10m_admin_0_countries.geojson')))
polys = {f['properties']['ADM0_A3']: prep(shape(f['geometry'])) for f in NE['features'] if f['properties']['ADM0_A3'] in ('LAO', 'KHM', 'CHN')}
fr, fc, fcty = [], [], []
for (r, c) in sorted(cand):
    p = Point(lon_c[c], lat_k[r])
    for k, g in polys.items():
        if g.contains(p): fr.append(r); fc.append(c); fcty.append(k); break
print('foreign cells:', len(fr), {k: fcty.count(k) for k in polys}, flush=True)
files = sorted(glob.glob(SRC + '*.h5')); months = [str(m) for m in Z['months']]
flat = np.array(fr) * nc + np.array(fc); nF = len(fr)
rad = np.full((len(months), nF), np.nan, np.float32); share = np.zeros((len(months), nF), np.float32); rad0 = rad.copy(); share0 = share.copy()
for t, mo in enumerate(months):
    R = np.full((7200, 2400), np.nan, np.float32); R0 = R.copy()
    for v, tile in enumerate(('h28v06', 'h28v07', 'h28v08')):
        f = [x for x in files if f'.A{mo}.' in x and tile in x]
        if not f: continue
        with h5py.File(f[0], 'r') as h:
            d = h['HDFEOS/GRIDS/VIIRS_Grid_DNB_2d/Data Fields']; x = d['AllAngle_Composite_Snow_Free'][:].astype(np.float32); q = d['AllAngle_Composite_Snow_Free_Quality'][:]
        x0 = x.copy(); x0[(x0 <= -999) | (q != 0)] = np.nan; R0[v * 2400:(v + 1) * 2400] = x0
        x[(x <= -999) | ~np.isin(q, (0, 2))] = np.nan; R[v * 2400:(v + 1) * 2400] = x
    for A, rr, ss in ((R, rad, share), (R0, rad0, share0)):
        blk = A.reshape(7200 // B, B, nc, B).transpose(0, 2, 1, 3).reshape(7200 // B, nc, B * B)[keep_rows].reshape(-1, B * B)[flat]
        cnt = np.isfinite(blk).sum(-1); rr[t] = np.where(cnt > 0, np.nansum(blk, -1) / np.maximum(cnt, 1), np.nan); ss[t] = cnt / (B * B)
cty = np.array(fcty)
out = dict(rad=np.concatenate([Z['rad'], rad], 1), share=np.concatenate([Z['share'], share], 1), rad_q0=np.concatenate([Z['rad_q0'], rad0], 1),
           share_q0=np.concatenate([Z['share_q0'], share0], 1), prod=Z['prod'], months=Z['months'],
           lon=np.r_[Z['lon'], lon_c[fc]], lat=np.r_[Z['lat'], lat_k[fr]], district=np.r_[Z['district'], -np.ones(nF, int)],
           old=np.r_[Z['old'].astype(object), cty.astype(object)], new=np.r_[Z['new'].astype(object), cty.astype(object)],
           grid_rows=np.r_[Z['grid_rows'], fr], grid_cols=np.r_[Z['grid_cols'], fc])
np.savez_compressed(OUT + 'panel.npz', **out); print('saved', OUT + 'panel.npz', 'cells', len(out['old']))
