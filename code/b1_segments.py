"""Paper B: provincial border segments of the pre-2025 map, classified as dissolved (both sides merged into the same new province
under Resolution 202/2025/QH15) or retained. Built from the 638 harmonised district polygons (huyen_G3_638.gpkg) and their province
assignment. A segment = the shared boundary between two adjacent old provinces. Output ../results/segments.json and segments.csv."""
import json, sqlite3, struct, numpy as np, pandas as pd, unicodedata, re
from shapely.geometry import Polygon, MultiPolygon
from shapely.ops import unary_union
from prov_codes import OLD2NEW, ORDER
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
        for _ in range(nn):
            p_, o = wkb_polys(b, o); out += p_
        return out, o
    raise ValueError(t)
def ascii_name(s):
    s = s.replace('Đ', 'D').replace('đ', 'd'); s = unicodedata.normalize('NFKD', s).encode('ascii', 'ignore').decode()
    return re.sub(r'\s+', ' ', s.replace('–', '-')).strip()
FIX = {'Hue': 'Thua Thien-Hue', 'Ba Ria Vung Tau': 'Ba Ria - Vung Tau', 'Ba Ria  Vung Tau': 'Ba Ria - Vung Tau', 'Thanh pho Ho Chi Minh': 'Ho Chi Minh city'}
con = sqlite3.connect('../data/boundaries/huyen_G3_638.gpkg')
g = pd.read_csv('../data/boundaries/vn_districts_G3.csv')
prov = g.province.map(ascii_name).map(lambda s: FIX.get(s, s)).values
geoms = {}
for row, blob in con.execute('select g3_row, geom from huyen_G3_638'):
    flags = blob[3]; env = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}[(flags >> 1) & 7]; pl = wkb_polys(bytes(blob[8 + env:]))[0]
    geoms[row] = MultiPolygon([Polygon(r[0], r[1:]) for r in pl]).buffer(0)
provpoly = {p: unary_union([geoms[i] for i in range(len(prov)) if prov[i] == p]).buffer(0) for p in sorted(set(prov))}
lat0 = np.deg2rad(16.0); kx, ky = 111.32 * np.cos(lat0), 110.57      # km per degree (approximate, for lengths)
recs = []; P = sorted(provpoly)
for a in range(len(P)):
    for b in range(a + 1, len(P)):
        pa, pb = provpoly[P[a]], provpoly[P[b]]
        if not pa.buffer(1e-4).intersects(pb): continue
        inter = pa.buffer(1e-4).intersection(pb.buffer(1e-4))          # thin sliver along the shared border
        if inter.is_empty or inter.area <= 0: continue
        # length of shared border ~ area of sliver / (2*buffer width); convert to km
        bnd = pa.boundary.intersection(pb.buffer(2e-4))
        xs = []
        def length_km(geom):
            L = 0.0
            for line in getattr(geom, 'geoms', [geom]):
                c = np.asarray(line.coords) if hasattr(line, 'coords') else None
                if c is None or len(c) < 2: continue
                d = np.diff(c, axis=0); L += np.sum(np.sqrt((d[:, 0] * kx) ** 2 + (d[:, 1] * ky) ** 2))
            return L
        L = length_km(bnd)
        if L < 1.0: continue
        recs.append(dict(prov_a=P[a], prov_b=P[b], new_a=OLD2NEW[P[a]], new_b=OLD2NEW[P[b]], dissolved=OLD2NEW[P[a]] == OLD2NEW[P[b]], length_km=round(L, 1)))
S = pd.DataFrame(recs); S.to_csv('../results/segments.csv', index=False)
summ = dict(n_segments=len(S), n_dissolved=int(S.dissolved.sum()), n_retained=int((~S.dissolved).sum()),
            km_dissolved=float(S[S.dissolved].length_km.sum()), km_retained=float(S[~S.dissolved].length_km.sum()),
            new_provinces_with_dissolved=int(S[S.dissolved].new_a.nunique()))
json.dump(summ, open('../results/segments.json', 'w'), indent=1); print(summ)
print(S[S.dissolved].sort_values('length_km', ascending=False).head(8).to_string(index=False))
