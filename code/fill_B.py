"""Paper B: assemble the manuscript from the design version (latex/paperB_border_v1_design.tex) and the new blocks in latex/tpl/,
then fill every @@TOKEN@@ from the result files in ../results. Output ../latex/paperB_border.tex.
delta convention: the paper's delta = omega^0/omega^1 (pre/post). b5_event_sar.py stores log(post/pre) as 'log_delta', so delta_hat = exp(-log_delta)."""
import json, re, math, numpy as np
R = '../results/'; L = '../latex/'
J = lambda f: json.load(open(R + f))
f2 = lambda x: f'{x:.2f}'; f3 = lambda x: f'{x:.3f}'
def sgn(x, d=3): return (f'{x:.{d}f}').replace('-', '$-$') if x < 0 else f'{x:.{d}f}'
def mathsgn(x, d=3): return f'{x:.{d}f}'   # inside $...$ a hyphen is already a minus
tok = {}
# ---------- SAR, night lights main ----------
M = J('event_sar_c0.5_lit0.0_cov0.8.json'); s = M['sar']; pl = s['placebo_log_delta']
ld, sdp, seh = s['log_delta'], pl['sd'], s['log_delta_se']
tok.update(NL_DHAT=f2(math.exp(-ld)), NL_CIPL_LO=f2(math.exp(-ld - 1.96 * sdp)), NL_CIPL_HI=f2(math.exp(-ld + 1.96 * sdp)),
           NL_CIH_LO=f2(math.exp(-ld - 1.96 * seh)), NL_CIH_HI=f2(math.exp(-ld + 1.96 * seh)), NL_PPL=f2(pl['p_two_sided']), NL_NPL=str(pl['n']),
           NL_MAXINC2=str(round(100 * (math.exp(ld + 1.96 * sdp) - 1))), NL_MAXINC1=str(round(100 * (math.exp(ld + 1.645 * sdp) - 1))),
           NL_LB1=f2(math.exp(-ld - 1.645 * sdp)), PL_MEAN=mathsgn(pl['mean']), PL_SD=f3(sdp), RHOI=f2(s['rho_pre'][0]),
           BD0=f2(s['bD_pre']), BR0=f2(s['bR_pre']), BD1=f2(s['bD_post']), BR1=f2(s['bR_post']),
           RCHG=mathsgn(s['retained_change_rho']), RCHGSE=f3(s['retained_change_rho_se']),
           SAR_M=f"{s['n_cells_pre']:,}".replace(',', '{,}'), SAR_NI=f"{s['nnz_pre']['I'] // 2:,}".replace(',', '{,}'), SAR_ND=str(s['nnz_pre']['D'] // 2), SAR_NR=str(s['nnz_pre']['R'] // 2),
           SAR_PREQ=', '.join(M['sar_quarters']['pre']), SAR_POSTQ=', '.join(M['sar_quarters']['post']))
rows = []
for lab, r_, se_, bd, br in (('Pre-reform', s['rho_pre'], s['rho_pre_se'], s['bD_pre'], s['bR_pre']), ('Post-reform', s['rho_post'], s['rho_post_se'], s['bD_post'], s['bR_post'])):
    rows.append(f"{lab} & {f3(r_[0])} ({f3(se_[0])}) & {f3(r_[1])} ({f3(se_[1])}) & {f3(r_[2])} ({f3(se_[2])}) & {f3(bd)} & {f3(br)}\\\\")
tok['SAR_ROWS'] = '\n'.join(rows)
# ---------- robustness ----------
rob = [('Night lights, main', 'event_sar_c0.5_lit0.0_cov0.8.json'), ('Night lights, lit cells (radiance $>0.5$)', 'event_sar_c0.5_lit0.5_cov0.8.json'),
       ('Night lights, all quarters', 'event_sar_c0.5_lit0.0_cov0.0.json'), ('NO$_2$, levels', 'event_sar_no2_c0.0_lit0.0_cov0.8.json'),
       ('NO$_2$, $\\log(\\mathrm{NO}_2+0.5)$', 'event_sar_no2log_c0.5_lit0.0_cov0.8.json')]
rr = []; npl = set()
for lab, f in rob:
    d = J(f)['sar']; p = d['placebo_log_delta']; l = d['log_delta']; npl.add(p['n'])
    rr.append(f"{lab} & {d['n_cells_pre']:,} & {f2(math.exp(-l))} & [{f2(math.exp(-l - 1.96 * p['sd']))},\\ {f2(math.exp(-l + 1.96 * p['sd']))}] & {f2(p['p_two_sided'])}\\\\".replace(',', '{,}', 1) if d['n_cells_pre'] >= 1000 else
              f"{lab} & {d['n_cells_pre']} & {f2(math.exp(-l))} & [{f2(math.exp(-l - 1.96 * p['sd']))},\\ {f2(math.exp(-l + 1.96 * p['sd']))}] & {f2(p['p_two_sided'])}\\\\")
tok['ROB_ROWS'] = '\n'.join(rr); tok['ROB_NPL'] = f'{min(npl)}--{max(npl)}' if len(npl) > 1 else str(min(npl))
lit = J('event_sar_c0.5_lit0.5_cov0.8.json')['sar']; allq = J('event_sar_c0.5_lit0.0_cov0.0.json')['sar']
no2 = J('event_sar_no2_c0.0_lit0.0_cov0.8.json'); no2l = J('event_sar_no2log_c0.5_lit0.0_cov0.8.json')['sar']
tok.update(ROB_LIT_M=f"{lit['n_cells_pre']:,}".replace(',', '{,}'), ROB_LIT_D=f2(math.exp(-lit['log_delta'])), ROB_ALLQ_M=f"{allq['n_cells_pre']:,}".replace(',', '{,}'), ROB_ALLQ_D=f2(math.exp(-allq['log_delta'])),
           ROB_NO2_D=f2(math.exp(-no2['sar']['log_delta'])), ROB_NO2L_D=f2(math.exp(-no2l['log_delta'])), NO2_BD0=f2(no2['sar']['bD_pre']))
# ---------- event study ----------
e = M['event_study']; el = J('event_sar_c0.5_lit0.5_cov0.8.json')['event_study']; en = no2['event_study']
tok.update(ES_NL_PREP=f2(e['pretrend_p']), ES_NL_PREP_LIT=f2(el['pretrend_p']), ES_NL_POSTMEAN=mathsgn(e['post_mean']), ES_NL_POSTSE=f3(e['post_mean_se']),
           ES_NL_POSTP=f2(e['post_joint_p']), ES_NO2_PREP=f3(en['pretrend_p']), ES_NO2_POSTMEAN=mathsgn(en['post_mean']), ES_NO2_POSTSE=f3(en['post_mean_se']),
           ES_NO2_POSTP=f2(en['post_joint_p']))
pre = no2['pre']; y = np.array([en['coef'][q] for q in pre]); se = np.array([en['se'][q] for q in pre]); x = np.arange(len(y)); w = 1 / se ** 2
X = np.c_[np.ones_like(x), x]; V = np.linalg.inv(X.T @ (w[:, None] * X)); b = V @ (X.T @ (w * y))
tok.update(ES_NO2_SLOPE=mathsgn(b[1]), ES_NO2_SLOPESE=f3(math.sqrt(V[1, 1])))
# ---------- comovement ----------
cm = [('All', 'comove_q0_c0.5_lit0.0.json'), ('Radiance $>0.5$', 'comove_q0_c0.5_lit0.5.json'), ('Radiance $>1$', 'comove_q0_c0.5_lit1.0.json'),
      ('Radiance $>0.5$, + gap-filled', 'comove_q02_c0.5_lit0.5.json')]
cr = []; dids = []; ps = []; segs = []
for lab, f in cm:
    d = J(f)
    for k in (1, 2):
        r_ = d[f'dist{k}']; dids.append(r_['DiD_segment_weighted']); ps.append(r_['p_randomisation']); segs.append((r_['n_segments_D'], r_['n_segments_R']))
        cr.append(f"{lab if k == 1 else ''} & {k} & {r_['types']['D']['n']} & {r_['types']['R']['n']} & {sgn(r_['DiD_segment_weighted'])} & {f3(r_['boot_se'])} & {f2(r_['p_randomisation'])}\\\\")
tok['COMOVE_ROWS'] = '\n'.join(cr)
tok.update(COMOVE_MIN=sgn(max(dids), 2), COMOVE_MAX=sgn(min(dids), 2), COMOVE_PMIN=f2(min(ps)),
           COMOVE_SEGS=f"dissolved {min(a for a, _ in segs)}--{max(a for a, _ in segs)}, retained {min(b_ for _, b_ in segs)}--{max(b_ for _, b_ in segs)}")
# ---------- balance ----------
B = J('balance.json'); names = dict(length_km='Length (km)', links='Cell links', log_light='Mean log(radiance$+0.5$)', lit_share='Share of lit cells (radiance $>0.5$)',
                                   no2='NO$_2$ ($10^{15}$ molec cm$^{-2}$)')
tok['BAL_ROWS'] = '\n'.join(f"{names[k]} & {B[k]['mean_dissolved']:.2f} & {B[k]['mean_retained']:.2f} & {sgn(B[k]['diff'], 2)} & {B[k]['p']:.2f}\\\\" for k in names)
tok['BAL_NO2N'] = f"{B['no2']['n_dissolved']} dissolved and {B['no2']['n_retained']} retained"
# ---------- assemble ----------
src = open(L + 'paperB_border_v1_design.tex').read().split('\n')
def lines(a, b): return '\n'.join(src[a - 1:b])
T = lambda f: open(L + 'tpl/' + f).read()
assert src[36].startswith('\\title') and src[73].startswith('% ====') and src[321].startswith('% ====') and src[339].startswith('% ====')
proof_c = r"""
\begin{proof}[Proof of Corollary~\ref{cor:common}]
Under (I1$'$), $\omega_s^0/\omega_s^1=\Lambda_s\delta/(\Lambda_s\nu_1)=\delta/\nu_1$ for a dissolved segment and $\omega_r^0/\omega_r^1=\Lambda_r\delta/(\Lambda_r\nu_1\delta)=1/\nu_1$ for a retained one; the ratio is $\delta$. The ratios $\omega_s^0/\omega_s^1$ are equal across the $S_d$ dissolved segments and across the $S_r$ retained segments, which gives $(S_d-1)+(S_r-1)$ restrictions.
\end{proof}
"""
bib_new = {
 'CombesLafourcadeMayer2005': r"\bibitem[Combes et~al.(2005)]{CombesLafourcadeMayer2005} Combes, P.-P., Lafourcade, M., \& Mayer, T. (2005). The trade-creating effects of business and social networks: Evidence from France. \emph{Journal of International Economics}, \emph{66}(1), 1--29. \url{https://doi.org/10.1016/j.jinteco.2004.07.003}",
 'HAQNO2': r"\bibitem[Goldberg(2024)]{HAQNO2} Goldberg, D. (2024). \emph{HAQAST Sentinel-5P TROPOMI nitrogen dioxide (NO$_2$) GLOBAL monthly Level 3 0.1 x 0.1 degree gridded data} (HAQ\_TROPOMI\_NO2\_GLOBAL\_M\_L3, Version 2.4) [Data set]. NASA Goddard Earth Sciences Data and Information Services Center. \url{https://doi.org/10.5067/KKPPL39PEIGE}",
 'NitschWolf2013': r"\bibitem[Nitsch and Wolf(2013)]{NitschWolf2013} Nitsch, V., \& Wolf, N. (2013). Tear down this wall: On the persistence of borders in trade. \emph{Canadian Journal of Economics}, \emph{46}(1), 154--179. \url{https://doi.org/10.1111/caje.12002}",
 'Roman2018': r"\bibitem[Rom\'an et~al.(2018)]{Roman2018} Rom\'an, M. O., Wang, Z., Sun, Q., Kalb, V., Miller, S. D., Molthan, A., Schultz, L., et~al. (2018). NASA's Black Marble nighttime lights product suite. \emph{Remote Sensing of Environment}, \emph{210}, 113--143. \url{https://doi.org/10.1016/j.rse.2018.03.017}",
 'VNP46A3': r"\bibitem[NASA VIIRS Land SIPS(2025)]{VNP46A3} NASA VIIRS Land Science Investigator-led Processing System. (2025). \emph{VIIRS/NPP lunar BRDF-adjusted nighttime lights monthly L3 global 15 arc second linear lat lon grid} (VNP46A3, Version 2) [Data set]. NASA Level 1 and Atmosphere Archive and Distribution System Distributed Active Archive Center. \url{https://doi.org/10.5067/VIIRS/VNP46A3.002}",
 'Wolf2000': r"\bibitem[Wolf(2000)]{Wolf2000} Wolf, H. C. (2000). Intranational home bias in trade. \emph{Review of Economics and Statistics}, \emph{82}(4), 555--563. \url{https://doi.org/10.1162/003465300559046}",
}
bib = lines(406, len(src)).split('\n'); items = [l for l in bib if l.startswith('\\bibitem')]; other = [l for l in bib if not l.startswith('\\bibitem')]
key = lambda l: re.search(r'\]\{([^}]+)\}', l).group(1)
allitems = sorted(items + list(bib_new.values()), key=lambda l: re.sub(r'[^a-z]', '', l.split(']')[0].lower().replace("\\'a", 'a')))
bibtxt = other[0] + '\n' + '\n'.join(allitems) + '\n' + '\n'.join(other[1:])
mid = lines(74, 223).replace(
 "The design therefore keeps $G$ frozen at its pre-reform (2024) value, restricts the post-reform window to the first two years, and checks infrastructure changes along each segment. With these restrictions $\\delta$ is the short-run administrative friction; the long-run effect of a merger on interaction also includes the induced change in infrastructure.",
 "A design should therefore keep $G$ at its pre-reform value and use a post-reform window that ends before merger-induced investment changes the physical interaction structure; the application in Section~\\ref{sec:app} uses rook contiguity on a fixed grid and the first five post-reform quarters. With these restrictions $\\delta$ is the short-run administrative friction; the long-run effect of a merger on interaction also includes the induced change in infrastructure.")
assert 'first five post-reform quarters' in mid
doc = '\n'.join([lines(1, 36), T('A_front.tex'), mid, T('B_corollary.tex'), lines(224, 259), T('C_pooled.tex'), lines(260, 321), T('D_app.tex'),
                 lines(340, 404), proof_c, bibtxt])
for k, v in tok.items(): doc = doc.replace(f'@@{k}@@', v)
left = sorted(set(re.findall(r'@@[A-Z0-9_]+@@', doc)))
assert not left, left
assert 'sec:design' not in doc, 'stale reference'
open(L + 'paperB_border.tex', 'w').write(doc)
print('filled', len(tok), 'tokens; delta_hat', tok['NL_DHAT'], 'CI', tok['NL_CIPL_LO'], tok['NL_CIPL_HI'], 'maxinc2', tok['NL_MAXINC2'], 'maxinc1', tok['NL_MAXINC1'])
