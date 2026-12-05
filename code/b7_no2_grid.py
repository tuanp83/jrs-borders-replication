"""Paper B, alternative outcome: monthly TROPOMI tropospheric NO2 panel on the native 0.1-degree grid for Vietnam.
Source: NASA HAQAST HAQ_TROPOMI_NO2_GLOBAL_M_L3 v2.4 (monthly means of QA >= 0.75 pixels; Tropospheric_NO2 in molec cm^-2, Number_obs).
Each 0.1-degree cell contains exactly four 0.05-degree cells of the night-light grid (b3_grid.py), which carry district, old-province and
new-province labels. A 0.1-degree cell is kept if at least 3 of its 4 sub-cells lie in Vietnam and they share one old province (cells split
between two old provinces are dropped, so every link type is well defined); its new province follows from the old one.
Output ../data/TROPOMI_NO2/grid01/panel.npz in the same layout as the night-light panel, so b5_event_sar.py runs on it unchanged:
rad_q0 = NO2 in 1e15 molec cm^-2, share_q0 = 1 if Number_obs >= 5 else 0, prod = a date after the month end (L3 monthly files are complete)."""
import os, glob, re, datetime as dt, numpy as np, h5py
from collections import Counter
from prov_codes import OLD2NEW
SRC = os.path.expanduser('../data/TROPOMI_NO2/HAQ_M_L3/'); OUT = os.path.expanduser('../data/TROPOMI_NO2/grid01/'); os.makedirs(OUT, exist_ok=True)
Z = np.load(os.path.expanduser('../data/VIIRS_BlackMarble/grid005/panel.npz'), allow_pickle=True)
pr = np.floor(Z['lat'] * 10 + 1e-6).astype(int); pc = np.floor(Z['lon'] * 10 + 1e-6).astype(int)   # parent 0.1-degree cell (south-west corner x10)
groups = {}
for k, key in enumerate(zip(pr, pc)): groups.setdefault(key, []).append(k)
cells = []
for key, ks in groups.items():
    olds = Counter(Z['old'][k] for k in ks)
    if len(ks) >= 3 and len(olds) == 1: cells.append((key, ks[0], next(iter(olds))))
cells.sort(); n = len(cells)
lat0 = np.array([(c[0][0] + 0.5) / 10 for c in cells]); lon0 = np.array([(c[0][1] + 0.5) / 10 for c in cells])
old = np.array([c[2] for c in cells]); new = np.array([OLD2NEW[o] for o in old]); district = np.array([Z['district'][c[1]] for c in cells])
files = sorted(glob.glob(SRC + '*.nc4'))
def mkey(f): m = re.search(r'Monthly_(\d{2})(\d{4})_', f); return int(m.group(2)), int(m.group(1))
files.sort(key=mkey)
with h5py.File(files[0], 'r') as h: LA = h['Latitude'][:]; LO = h['Longitude'][:]
ri = np.array([int(np.argmin(np.abs(LA - y))) for y in lat0]); ci = np.array([int(np.argmin(np.abs(LO - x))) for x in lon0])
assert np.max(np.abs(LA[ri] - lat0)) < 0.01 and np.max(np.abs(LO[ci] - lon0)) < 0.01
rad = np.full((len(files), n), np.nan, np.float32); shr = np.zeros((len(files), n), np.float32); months = []; prod = []
for t, f in enumerate(files):
    y, m = mkey(f)
    with h5py.File(f, 'r') as h:
        v = h['Tropospheric_NO2'][:][ri, ci]; nob = h['Number_obs'][:][ri, ci]
    ok = (v > -998) & (nob > -998); rad[t, ok] = v[ok] / 1e15; shr[t] = (ok & (nob >= 5)).astype(np.float32)
    d0 = dt.date(y, m, 1); months.append(f'{y}{d0.timetuple().tm_yday:03d}')
    nxt = dt.date(y + (m == 12), m % 12 + 1, 15); prod.append(f'{nxt.year}{nxt.timetuple().tm_yday:03d}')
    print(f'{y}-{m:02d} cells with data {np.mean(shr[t] > 0):.3f}, median NO2 {np.nanmedian(rad[t]):.2f}e15', flush=True)
np.savez_compressed(OUT + 'panel.npz', rad=rad, share=shr, rad_q0=rad, share_q0=shr, prod=np.array(prod), months=np.array(months), lon=lon0, lat=lat0,
                    district=district, old=old, new=new, grid_rows=np.array([c[0][0] for c in cells]), grid_cols=np.array([c[0][1] for c in cells]))
print('cells', n, 'months', len(files), '->', OUT + 'panel.npz')
