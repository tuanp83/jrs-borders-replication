"""Paper B (JRS), positive control at a coarser scale: aggregate the border panel of b11 (0.05-degree cells, Vietnam plus neighbouring
Laos, Cambodia and China) into 0.2-degree cells (4 x 4 blocks, about 20 km). Monthly radiance = mean over the block's cells with data;
pixel share = mean share over the block's cells; labels (old province or country code, new province, district) = majority of the block's cells.
Output ../data/VIIRS_BlackMarble/grid02_border/panel.npz (same layout)."""
import os, collections, numpy as np
SRCP = os.environ.get('SRCP', 'grid005_border'); OUTP = os.environ.get('OUTP', 'grid02_border')
Z = dict(np.load(os.path.expanduser(f'../data/VIIRS_BlackMarble/{SRCP}/panel.npz'), allow_pickle=True)); OUT = os.path.expanduser(f'../data/VIIRS_BlackMarble/{OUTP}/'); os.makedirs(OUT, exist_ok=True)
blk = collections.defaultdict(list)
for i, (r, c) in enumerate(zip(Z['grid_rows'], Z['grid_cols'])): blk[(r // 4, c // 4)].append(i)
keys = sorted(blk); maj = lambda a, ix: collections.Counter(a[ix].tolist()).most_common(1)[0][0]
o = {k: [] for k in ('old', 'new', 'district', 'lon', 'lat')}; R = {k: [] for k in ('rad', 'share', 'rad_q0', 'share_q0')}
for key in keys:
    ix = np.array(blk[key]); o['old'].append(maj(Z['old'], ix)); o['new'].append(maj(Z['new'], ix)); o['district'].append(maj(Z['district'], ix))
    o['lon'].append(float(Z['lon'][ix].mean())); o['lat'].append(float(Z['lat'][ix].mean()))
    for k in ('rad', 'rad_q0'):
        with np.errstate(all='ignore'): R[k].append(np.nanmean(Z[k][:, ix], 1))
    for k in ('share', 'share_q0'): R[k].append(Z[k][:, ix].mean(1))
out = {k: np.array(v, dtype=object if k in ('old', 'new') else None) for k, v in o.items()}
out.update({k: np.stack(v, 1).astype(np.float32) for k, v in R.items()})
out.update(prod=Z['prod'], months=Z['months'], grid_rows=np.array([k[0] for k in keys]), grid_cols=np.array([k[1] for k in keys]))
np.savez_compressed(OUT + 'panel.npz', **out); print('coarse cells', len(keys), collections.Counter(x for x in out['old'] if x in ('LAO', 'KHM', 'CHN')))
