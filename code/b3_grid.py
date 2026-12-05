"""Paper B: monthly night-light panel on a ~5 km grid for Vietnam from NASA Black Marble VNP46A3 (version 002).
Pixels: AllAngle_Composite_Snow_Free radiance (nW cm^-2 sr^-1). Two versions: rad (Quality 0 good or 2 gap-filled) and rad_q0 (Quality 0 only;
main, because gap-filled pixels carry earlier months forward). prod = production date (YYYYDDD) of the month's tiles.
Grid: 0.05-degree cells (12 x 12 pixels of 15 arc-seconds), cell value = mean of kept pixels; share of kept pixels recorded.
Cells are assigned to the 638 harmonised districts by the district polygon containing the cell centre (huyen_G3_638.gpkg),
hence to the 63 old and 34 new provinces (Resolution 202/2025/QH15). Output ../data/VIIRS_BlackMarble/grid005/panel.npz"""
import os, glob, re, sqlite3, struct, unicodedata, numpy as np, pandas as pd, h5py
from matplotlib.path import Path
from prov_codes import OLD2NEW
SRC = os.path.expanduser('../data/VIIRS_BlackMarble/VNP46A3/'); OUT = os.path.expanduser('../data/VIIRS_BlackMarble/grid005/'); os.makedirs(OUT, exist_ok=True)
B = 12; RES = 15 / 3600.0
files = sorted(glob.glob(SRC + '*.h5')); months = sorted({re.search(r'\.A(\d{7})\.', f).group(1) for f in files})
# ---- district raster at cell centres (lon 100-110, lat 0-30 mosaic of h28v06..v08; we keep lat 8-24)
lon_c = 100 + (np.arange(2400 // B) + 0.5) * B * RES; lat_c = 30 - (np.arange(7200 // B) + 0.5) * B * RES
keep_rows = np.where((lat_c > 8.0) & (lat_c < 24.0))[0]; lat_k = lat_c[keep_rows]
LON, LAT = np.meshgrid(lon_c, lat_k); pts = np.c_[LON.ravel(), LAT.ravel()]
def wkb_polys(b, o=0):
    end = '<' if b[o] == 1 else '>'; t = struct.unpack(end + 'I', b[o + 1:o + 5])[0]; o += 5
    base = t % 1000; dim = 2 + (t // 1000 in (1, 2)) + (t // 1000 == 3) * 2
    if t & 0x80000000: base = t & 0xFF; dim = 3
    if base == 3:
        nr = struct.unpack(end + 'I', b[o:o + 4])[0]; o += 4; rings = []
        for _ in range(nr):
            npt = struct.unpack(end + 'I', b[o:o + 4])[0]; o += 4
            a = np.frombuffer(b[o:o + 8 * dim * npt], dtype=end + 'f8').reshape(npt, dim)[:, :2]; o += 8 * dim * npt; rings.append(a)
        return [rings], o
    if base == 6:
        nn = struct.unpack(end + 'I', b[o:o + 4])[0]; o += 4; out = []
        for _ in range(nn): p_, o = wkb_polys(b, o); out += p_
        return out, o
con = sqlite3.connect('../data/boundaries/huyen_G3_638.gpkg')
lab = -np.ones(len(pts), int)
for row, blob in con.execute('select g3_row, geom from huyen_G3_638'):
    flags = blob[3]; env = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[(flags >> 1) & 7]
    for rings in wkb_polys(bytes(blob[8 + env:]))[0]:
        verts = np.concatenate(rings); codes = []
        for r in rings: codes += [Path.MOVETO] + [Path.LINETO] * (len(r) - 2) + [Path.CLOSEPOLY]
        pth = Path(verts, codes); bb = pth.get_extents(); m = (pts[:, 0] >= bb.x0) & (pts[:, 0] <= bb.x1) & (pts[:, 1] >= bb.y0) & (pts[:, 1] <= bb.y1)
        idx = np.where(m)[0]; inside = pth.contains_points(pts[idx]); lab[idx[inside]] = row
cells = np.where(lab >= 0)[0]; print('cells in Vietnam:', len(cells), flush=True)
def ascii_name(s):
    s = s.replace('Đ', 'D').replace('đ', 'd'); s = unicodedata.normalize('NFKD', s).encode('ascii', 'ignore').decode(); return re.sub(r'\s+', ' ', s.replace('–', '-')).strip()
FIX = {'Hue': 'Thua Thien-Hue', 'Ba Ria Vung Tau': 'Ba Ria - Vung Tau', 'Ba Ria  Vung Tau': 'Ba Ria - Vung Tau', 'Thanh pho Ho Chi Minh': 'Ho Chi Minh city'}
g = pd.read_csv('../data/boundaries/vn_districts_G3.csv'); prov = g.province.map(ascii_name).map(lambda s: FIX.get(s, s)).values
old = np.array([prov[d] for d in lab[cells]]); new = np.array([OLD2NEW[p] for p in old])
# ---- monthly values
nr, nc = len(keep_rows), 2400 // B
rad = np.full((len(months), len(cells)), np.nan, np.float32); share = np.zeros((len(months), len(cells)), np.float32)
rad0 = np.full((len(months), len(cells)), np.nan, np.float32); share0 = np.zeros((len(months), len(cells)), np.float32); prod = []
for t, mo in enumerate(months):
    R = np.full((7200, 2400), np.nan, np.float32); R0 = np.full((7200, 2400), np.nan, np.float32); pdates = []
    for v, tile in enumerate(('h28v06', 'h28v07', 'h28v08')):
        f = [x for x in files if f'.A{mo}.' in x and tile in x]
        if not f: continue
        with h5py.File(f[0], 'r') as h:
            d = h['HDFEOS/GRIDS/VIIRS_Grid_DNB_2d/Data Fields']; x = d['AllAngle_Composite_Snow_Free'][:].astype(np.float32); q = d['AllAngle_Composite_Snow_Free_Quality'][:]
        pdates.append(re.search(r'\.002\.(\d{7})', f[0]).group(1))
        x0 = x.copy(); x0[(x0 <= -999) | (q != 0)] = np.nan; R0[v * 2400:(v + 1) * 2400] = x0
        x[(x <= -999) | ~np.isin(q, (0, 2))] = np.nan; R[v * 2400:(v + 1) * 2400] = x
    blk = R.reshape(7200 // B, B, nc, B).transpose(0, 2, 1, 3).reshape(7200 // B, nc, B * B)[keep_rows]
    ok = np.isfinite(blk); cnt = ok.sum(-1); mean = np.where(cnt > 0, np.nansum(blk, -1) / np.maximum(cnt, 1), np.nan)
    rad[t] = mean.ravel()[cells]; share[t] = (cnt / (B * B)).ravel()[cells]
    blk0 = R0.reshape(7200 // B, B, nc, B).transpose(0, 2, 1, 3).reshape(7200 // B, nc, B * B)[keep_rows]; ok0 = np.isfinite(blk0); c0 = ok0.sum(-1)
    rad0[t] = np.where(c0 > 0, np.nansum(blk0, -1) / np.maximum(c0, 1), np.nan).ravel()[cells]; share0[t] = (c0 / (B * B)).ravel()[cells]; prod.append(min(pdates) if pdates else '')
    print(mo, 'cells with data %.3f, median radiance %.3f' % (np.mean(np.isfinite(rad[t])), np.nanmedian(rad[t])), flush=True)
np.savez_compressed(OUT + 'panel.npz', rad=rad, share=share, rad_q0=rad0, share_q0=share0, prod=np.array(prod), months=np.array(months), lon=pts[cells, 0], lat=pts[cells, 1], district=lab[cells], old=old, new=new,
                    grid_rows=(cells // nc), grid_cols=(cells % nc), nc=nc, nr=nr)
print('saved', OUT + 'panel.npz')
