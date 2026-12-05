"""Paper B (JRS version B), H6: pooled (type-level) weights as information-weighted means of segment-level log weights.
Segment-level model: one log weight per border segment present in the sample (theta = (r, l_s)); type-level model theta = L beta,
beta = (r, l_D, l_R). First-order pseudo-true map  Pi = (L'HL)^{-1} L'H, with H the observed Hessian of the concentrated hQML
criterion in theta at the type-level estimates. Only H L is needed (mixed central differences).
Output ../results/B/pooled_weights.json: for each period the weights of the rows l_D and l_R on each segment, and summaries."""
import sys, os, json, types as _t, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
src = open('b10_checks.py').read(); sys.argv = ['b10_checks.py', 'none', '0.5', '0.0']
exec(src.split("qi = {q: k for k, q in enumerate(Q)}")[0])
import bB1_norm
bB1_norm.minimize = lambda f, x0, **k: _t.SimpleNamespace(x=np.array(x0, float), fun=f(np.array(x0, float)), success=True)   # evaluate only
fit_norm = bB1_norm.make_fit_norm(n, L, Y, within, litv, detrend); cells = cells_for([preS, postS]); inS = np.zeros(n, bool); inS[cells] = True
M = json.load(open('../results/B/main_norm.json'))['hqml']; actual = json.load(open('../results/plans.json'))['actual']
gid = {p: k for k, g in enumerate(actual) for p in g}
nl = {}
for i, j, t, s in L:
    if inS[i] and inS[j] and t != 'I': nl[s] = nl.get(s, 0) + 1
segs = sorted(nl); isD = np.array([s[0] in gid and s[1] in gid and gid[s[0]] == gid[s[1]] for s in segs]); S_ = len(segs)
typer = lambda i, j, t, s: t if t == 'I' else s
Lm = np.zeros((1 + S_, 3)); Lm[0, 0] = 1; Lm[1:, 1] = isD; Lm[1:, 2] = ~isD
out = dict(segments=[list(map(str, s)) for s in segs], links=[nl[s] for s in segs], dissolved=isD.tolist())
for lab, T in (('pre', preS), ('post', postS)):
    beta = np.array(M[lab]['x']); th = Lm @ beta
    f = fit_norm(T, cells, typer, segs, hetero=True, start=th, return_parts=True); nll = f['_parts']['nll']
    assert abs(f['nll'] - M[lab]['nll']) < 1e-4 * abs(M[lab]['nll']), (f['nll'], M[lab]['nll'])
    h = 3e-3; G = np.zeros((1 + S_, 3))
    for k in range(3):
        d = Lm[:, k] * h
        for j in range(1 + S_):
            e = np.zeros(1 + S_); e[j] = h
            G[j, k] = (nll(th + d + e) - nll(th + d - e) - nll(th - d + e) + nll(th - d - e)) / (4 * h * h)
    A = Lm.T @ G; A = (A + A.T) / 2; Pi = np.linalg.solve(A, G.T); V = np.linalg.inv(A)
    out[lab] = dict(Pi_D=Pi[1].tolist(), Pi_R=Pi[2].tolist(), V_beta=V.tolist(), V_stored=M[lab]['V_x'], PiL=(Pi @ Lm).tolist())
    print(lab, 'PiL', np.round(Pi @ Lm, 4).tolist(), 'se', np.sqrt(np.diag(V)), M[lab]['se_x'], flush=True)
c0 = np.array(out['pre']['Pi_D']) - np.array(out['pre']['Pi_R']); c1 = np.array(out['post']['Pi_D']) - np.array(out['post']['Pi_R']); dc = (c0 - c1)[1:]
w = np.array(out['links'], float)
summ = dict(half_l1_D=float(0.5 * np.abs(dc[isD]).sum()), half_l1_R=float(0.5 * np.abs(dc[~isD]).sum()), sum_D=float(dc[isD].sum()), sum_R=float(dc[~isD].sum()))
for lab in ('pre', 'post'):
    pD = np.array(out[lab]['Pi_D'])[1:]; pR = np.array(out[lab]['Pi_R'])[1:]
    summ[lab] = dict(corr_D_links=float(np.corrcoef(pD[isD], w[isD])[0, 1]), corr_R_links=float(np.corrcoef(pR[~isD], w[~isD])[0, 1]), min_D=float(pD[isD].min()), max_D=float(pD[isD].max()),
                     min_R=float(pR[~isD].min()), max_R=float(pR[~isD].max()), cross_D_on_R_l1=float(np.abs(pD[~isD]).sum()), cross_R_on_D_l1=float(np.abs(pR[isD]).sum()),
                     eff_D=float(1 / (pD[isD] ** 2).sum()), eff_R=float(1 / (pR[~isD] ** 2).sum()), l1_dev_from_linkshare_D=float(np.abs(pD[isD] - w[isD] / w[isD].sum()).sum()),
                     l1_dev_from_linkshare_R=float(np.abs(pR[~isD] - w[~isD] / w[~isD].sum()).sum()))
out['summary'] = summ; json.dump(out, open('../results/B/pooled_weights.json', 'w')); print(json.dumps(summ, indent=1))
