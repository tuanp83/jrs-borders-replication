"""Paper B, reduced-form check: does comovement across dissolved provincial borders rise after 1 July 2025, relative to retained borders?
Data: ../data/VIIRS_BlackMarble/grid005/panel.npz (0.05-degree cells, monthly). Main version: Quality-0 pixels only.
Steps
 1. Months whose tiles were produced before the end of the month are dropped (incomplete composites).
 2. Quarterly cell means of log(rad + c) over the months with data (at least 2 months and a pixel share of at least 0.3 per month).
 3. Within transformation: cell effects and region x quarter effects (six GSO regions of the old province), by alternating projections
    with missing values.
 4. Periods: pre = up to 2025Q1, anticipation window 2025Q2 excluded, post = 2025Q3 onwards.
 5. Links: rook-adjacent cell pairs (distance 1) and, as a robustness check, cell pairs at distance 2 along rows/columns. Types: internal
    (same old province), dissolved (different old, same new province), retained (different new province). Segment = pair of old provinces.
 6. Comovement of a link in a period = correlation of the two demeaned series (>= 4 common quarters); statistic = mean Fisher z by type.
    DiD = [z_D(post) - z_D(pre)] - [z_R(post) - z_R(pre)].
 7. Inference: randomisation over the 134 cross-border segments (the 30 'dissolved' labels permuted, 2,000 draws); and a segment-cluster
    bootstrap. Event study: quarter-by-quarter mean cross-product of standardised demeaned values, dissolved minus retained.
Usage: python3 b4_comove.py [version: q0|q02] [c] [lit_threshold]   -> ../results/comove_<version>_c<c>_lit<thr>.json"""
import sys, json, os, numpy as np
from prov_codes import ORDER, OLD2NEW
ver = sys.argv[1] if len(sys.argv) > 1 else 'q0'; c = float(sys.argv[2]) if len(sys.argv) > 2 else 0.5; thr = float(sys.argv[3]) if len(sys.argv) > 3 else 0.0
Z = np.load(os.path.expanduser('../data/VIIRS_BlackMarble/grid005/panel.npz'), allow_pickle=True)
rad = Z['rad_q0'] if ver == 'q0' else Z['rad']; shr = Z['share_q0'] if ver == 'q0' else Z['share']
months = [str(m) for m in Z['months']]; prod = [str(p) for p in Z['prod']]
import datetime as dt
def ym(doy7): d = dt.date(int(doy7[:4]), 1, 1) + dt.timedelta(int(doy7[4:]) - 1); return d.year, d.month
def month_end(y, m): return (dt.date(y + (m == 12), m % 12 + 1, 1) - dt.timedelta(1))
keep = []
for t, (mo, pr) in enumerate(zip(months, prod)):
    y, m = ym(mo); pdate = dt.date(int(pr[:4]), 1, 1) + dt.timedelta(int(pr[4:]) - 1) if pr else None
    keep.append(pdate is not None and pdate > month_end(y, m))
yq = [ym(mo) for mo in months]; qlab = [f'{y}Q{(m - 1) // 3 + 1}' for y, m in yq]
Q = sorted(set(q for q, k in zip(qlab, keep) if k)); nQ = len(Q); n = rad.shape[1]
Y = np.full((nQ, n), np.nan)
for k, q in enumerate(Q):
    ts = [t for t in range(len(months)) if qlab[t] == q and keep[t]]
    v = np.log(rad[ts] + c); v[shr[ts] < 0.3] = np.nan; cnt = np.isfinite(v).sum(0)
    Y[k] = np.where(cnt >= 2, np.nanmean(np.where(np.isfinite(v), v, np.nan), 0), np.nan)
sizes = [11, 14, 14, 5, 6, 13]; reg_of = {}; k0 = 0
for r, s_ in enumerate(sizes):
    for p in ORDER[k0:k0 + s_]: reg_of[p] = r
    k0 += s_
old = Z['old']; new = Z['new']; reg = np.array([reg_of[p] for p in old])
# within: cell + region x quarter, alternating projections
D = Y.copy(); M = np.isfinite(D)
for it in range(50):
    cm = np.nanmean(D, 0); D = D - cm[None, :]
    for r in range(6):
        sel = reg == r; rq = np.nanmean(D[:, sel], 1); D[:, sel] = D[:, sel] - rq[:, None]
D[~M] = np.nan
pre = [i for i, q in enumerate(Q) if q <= '2025Q1']; post = [i for i, q in enumerate(Q) if q >= '2025Q3']
litv = np.nanmean(rad[[t for t in range(len(months)) if keep[t] and qlab[t] <= '2025Q1']], 0)
rows = Z['grid_rows']; cols = Z['grid_cols']; idx = {(a, b): i for i, (a, b) in enumerate(zip(rows, cols))}
def links(dist):
    L = []
    for i, (a, b) in enumerate(zip(rows, cols)):
        for da, db in ((0, dist), (dist, 0)):
            j = idx.get((a + da, b + db))
            if j is None: continue
            if old[i] == old[j]: t, s = 'I', None
            elif new[i] == new[j]: t, s = 'D', tuple(sorted((old[i], old[j])))
            else: t, s = 'R', tuple(sorted((old[i], old[j])))
            L.append((i, j, t, s))
    return L
def corr(i, j, T):
    a, b = D[T, i], D[T, j]; m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 4: return np.nan
    a, b = a[m] - a[m].mean(), b[m] - b[m].mean(); d = np.sqrt((a @ a) * (b @ b))
    return np.nan if d == 0 else float(np.arctanh(np.clip((a @ b) / d, -0.999, 0.999)))
out = dict(version=ver, c=c, lit_threshold=thr, quarters=Q, pre=[Q[i] for i in pre], post=[Q[i] for i in post])
for dist in (1, 2):
    L = [l for l in links(dist) if litv[l[0]] > thr and litv[l[1]] > thr]
    zpre = np.array([corr(i, j, pre) for i, j, _, _ in L]); zpost = np.array([corr(i, j, post) for i, j, _, _ in L])
    typ = np.array([l[2] for l in L]); seg = [l[3] for l in L]; ok = np.isfinite(zpre) & np.isfinite(zpost)
    dz = zpost - zpre
    res = {t: dict(n=int(((typ == t) & ok).sum()), pre=float(np.mean(zpre[(typ == t) & ok])), post=float(np.mean(zpost[(typ == t) & ok]))) for t in 'IDR'}
    for t in 'IDR': res[t]['change'] = res[t]['post'] - res[t]['pre']
    did = res['D']['change'] - res['R']['change']
    # segment-level change means for cross-border links
    segs = sorted({s for s in seg if s is not None}); sid = {s: k for k, s in enumerate(segs)}
    lab = np.array([OLD2NEW[s[0]] == OLD2NEW[s[1]] for s in segs])
    segsum = np.zeros(len(segs)); segcnt = np.zeros(len(segs))
    for k, (s, d_, o_) in enumerate(zip(seg, dz, ok)):
        if s is not None and o_: segsum[sid[s]] += d_; segcnt[sid[s]] += 1
    use = segcnt > 0
    def stat(lb):
        w = segcnt * use; return float(np.sum((segsum)[lb & use]) / max(np.sum(w[lb]), 1) - np.sum(segsum[~lb & use]) / max(np.sum(w[~lb]), 1))
    obs = stat(lab); rng = np.random.default_rng(1); perm = np.array([stat(rng.permutation(lab)) for _ in range(2000)])
    p_ri = float(np.mean(np.abs(perm) >= abs(obs)))
    # segment-cluster bootstrap of the DiD
    idsD = np.where(lab & use)[0]; idsR = np.where(~lab & use)[0]; bs = []
    for _ in range(2000):
        a = rng.choice(idsD, len(idsD)); b = rng.choice(idsR, len(idsR))
        bs.append(segsum[a].sum() / segcnt[a].sum() - segsum[b].sum() / segcnt[b].sum())
    # event study: mean cross-product of standardised demeaned values by quarter, dissolved minus retained
    sd = np.nanstd(D, 0); ev = []
    for qk in range(nQ):
        xp = np.array([D[qk, i] * D[qk, j] / (sd[i] * sd[j]) if np.isfinite(D[qk, i]) and np.isfinite(D[qk, j]) else np.nan for i, j, _, _ in L])
        ev.append(float(np.nanmean(xp[typ == 'D']) - np.nanmean(xp[typ == 'R'])))
    base = np.nanmean([ev[i] for i in pre]); ev = [e - base for e in ev]
    out[f'dist{dist}'] = dict(types=res, DiD=did, DiD_segment_weighted=obs, p_randomisation=p_ri, boot_se=float(np.std(bs)),
                              n_segments_D=int((lab & use).sum()), n_segments_R=int((~lab & use).sum()), event_study=dict(zip(Q, ev)))
    print(f"[{ver} c={c} lit>{thr} dist{dist}] links D {res['D']['n']} R {res['R']['n']} I {res['I']['n']} | change z: D {res['D']['change']:+.3f} R {res['R']['change']:+.3f} I {res['I']['change']:+.3f} | "
          f"DiD {did:+.3f}; segment-weighted {obs:+.3f} (boot s.e. {np.std(bs):.3f}, RI p={p_ri:.3f}; segments D {(lab & use).sum()} R {(~lab & use).sum()})", flush=True)
print('quarters used:', Q[0], '...', Q[-1], f'({nQ}); pre {len(pre)} post {len(post)}; months dropped as incomplete:', [m for m, k in zip(months, keep) if not k])
json.dump(out, open(f'../results/comove_{ver}_c{c}_lit{thr}.json', 'w'), indent=1)
