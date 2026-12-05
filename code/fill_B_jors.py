"""Paper B, JORS version: build latex/jors/paperB_jors.tex (main) and latex/jors/paperB_supplement.tex (Online Supplement) from
latex/paperB_border_v2.tex (theory, frozen) and latex/tpl_jors/*.tex, filling every @@TOKEN@@ from ../results/*.json.
Main and supplement cross-reference each other with the xr package (compile the supplement first, then the main text, twice each)."""
import json, glob, math, re, os, numpy as np
R = '../results/'; L = '../latex/'; OUT = L + 'jors/'; os.makedirs(OUT, exist_ok=True)
J = lambda f: json.load(open(R + f))
f2 = lambda x: f'{x:.2f}'; f3 = lambda x: f'{x:.3f}'
def mm(x, d=3): return f'{x:.{d}f}'
def tx(x, d=3): s = f'{x:.{d}f}'; return s.replace('-', '$-$') if s.startswith('-') else s
v2 = open(L + 'paperB_border_v2.tex').read().split('\n'); lines = lambda a, b: '\n'.join(v2[a - 1:b])
T = {}
# ---------- feasible-plan inference, plan value, main estimates ----------
S = J('planri_summary.json'); PV = J('plan_value.json'); M = J('event_sar_c0.5_lit0.0_cov0.8.json'); s = M['sar']
T.update(RI_DHAT=f2(S['actual_delta']), RI_DLO=f2(S['delta_ci95'][0]), RI_DHI=f2(S['delta_ci95'][1]), RI_P=f2(S['p_logdelta']), RI_PDID=f3(S['p_did']),
         RI_INC2=str(round(100 * S['max_increase_two_sided'])), RI_INC1=f"{100 * S['max_increase_one_sided']:.1f}", RI_DLO1=f3(S['delta_lower95_onesided']),
         RI_SD=f3(S['null_logdelta_sd']), RI_NDEF=f"{S['n_logdelta_defined']:,}".replace(',', '{,}'))
assert abs(1 / round(S['delta_ci95'][0], 2) - 1 - S['max_increase_two_sided']) < 0.01, 'printed bound and printed interval end disagree'
sd = S['null_logdelta_sd']; mde = {q: math.exp(2.80 * sd * math.sqrt(2 / (q - 1))) - 1 for q in (3, 4, 6, 8, 12)}
T.update(MDE3=str(round(100 * mde[3])), MDE8=str(round(100 * mde[8])), MDE12=str(round(100 * mde[12])), MDE_ROW=' & '.join(str(round(100 * mde[q])) for q in (3, 4, 6, 8, 12)))
T.update(PV_ACT=str(PV['actual_links']), PV_TOT=f"{PV['total_cross_links']:,}".replace(',', '{,}'), PV_MEAN=f"{PV['plans_links_mean']:.0f}",
         PV_PCTL=f"{100 * PV['actual_links_percentile']:.1f}th", PV_LITPCTL=f"{100 * PV['actual_lit_percentile']:.1f}th", PV_PCT=f"{100 * PV['actual_links_percentile']:.0f}",
         PV_GAIN=f"{PV['gain_bound_links']:.0f}", PV_GAINSH=f"{100 * PV['gain_bound_share_of_cross']:.1f}")
T.update(BD0=f2(s['bD_pre']), BR0=f2(s['bR_pre']), BD1=f2(s['bD_post']), BR1=f2(s['bR_post']), SAR_PREQ=', '.join(M['sar_quarters']['pre']), SAR_POSTQ=', '.join(M['sar_quarters']['post']),
         SAR_M=f"{s['n_cells_pre']:,}".replace(',', '{,}'), SAR_NI=f"{s['nnz_pre']['I'] // 2:,}".replace(',', '{,}'), SAR_ND=str(s['nnz_pre']['D'] // 2), SAR_NR=str(s['nnz_pre']['R'] // 2))
T['SAR_ROWS'] = '\n'.join(f"{lab} & {f3(r[0])} ({f3(e[0])}) & {f3(r[1])} ({f3(e[1])}) & {f3(r[2])} ({f3(e[2])}) & {f3(bd)} & {f3(br)}\\\\" for lab, r, e, bd, br in
                          (('Pre-reform', s['rho_pre'], s['rho_pre_se'], s['bD_pre'], s['bR_pre']), ('Post-reform', s['rho_post'], s['rho_post_se'], s['bD_post'], s['bR_post'])))
H = J('check_hqml.json'); T.update(HQ_D=f2(H['delta']), HQ_BD0=f2(H['bD0']), HQ_BR0=f2(H['bR0']))
if os.path.exists(R + 'planri_summary_hqml.json'):
    SH = J('planri_summary_hqml.json'); T.update(HQ_P=f2(SH['p_logdelta']), HQ_DLO=f2(SH['delta_ci95'][0]), HQ_DHI=f2(SH['delta_ci95'][1]), HQ_INC2=str(round(100 * SH['max_increase_two_sided'])))
names = dict(length_km='Length (km)', links='Cell links', log_light='Mean log(radiance$+0.5$)', lit_share='Share of lit cells', no2='NO$_2$ ($10^{15}$ molec cm$^{-2}$)')
B = S['balance_plans']; T.update(BAL_P_LEN=f2(B['length_km']['p_two_sided']), BAL_P_LINKS=f2(B['links']['p_two_sided']), BAL_P_LIGHT=f2(B['log_light']['p_two_sided']), BAL_P_NO2=f2(B['no2']['p_two_sided'])); T['BAL_ROWS'] = '\n'.join(f"{names[k]} & {tx(B[k]['actual_diff'], 2)} & {tx(B[k]['plans_mean'], 2)} & {B[k]['plans_sd']:.2f} & {B[k]['p_two_sided']:.2f}\\\\" for k in names)
# shift simulation
for d, k in (('0.8', '08'), ('1.0', '10'), ('1.25', '125')):
    x = np.array([v for f in glob.glob(R + f'shift_{d}_s*.json') for v in json.load(open(f))['log_delta'] if v is not None])
    T[f'SH_M{k}'] = tx(x.mean()); T[f'SH_S{k}'] = f3(x.std())
# diagnostics
PS = J('check_presplit.json'); SE = J('check_season.json'); DI = J('check_district.json'); NA = J('check_national_border_lit0.0.json'); NF = J('check_fake_no2.json'); LO = J('check_loo.json')
N3 = J('check_no25q1.json'); TR = J('check_trend.json')
T.update(PS_D=f2(PS['delta']), PS_BD0=f2(PS['bD0']), PS_BD1=f2(PS['bD1']), SE_D=f2(SE['delta']), DI_B0=f2(DI['bIc0']), DI_D=f2(DI['delta_district']),
         NAT_LAO=f2(NA['b_pre']['N_LAO']), NAT_KHM=f2(NA['b_pre']['N_KHM']), NAT_CHN=f2(NA['b_pre']['N_CHN']), NAT_R=f2(NA['b_pre']['R']),
         NF_SD=f2(NF['sd_log_fake']), NF_D=f2(NF['actual']['delta']), NF_P=f2(NF['p_two_sided']), LOO_MIN=f2(LO['delta_min']), LOO_MAX=f2(LO['delta_max']))
spec = [json.load(open(f)) for f in glob.glob(R + 'check_spec_*.json')]; s3 = [d['delta'] for d in spec if len(d['post']) >= 3 and d['delta']]
T.update(SC_MIN=f2(min(s3)), SC_MAX=f2(max(s3)), SC_N3=str(len(s3)))
diag = [('Placebo reform in the pre-reform period', '2022Q4--2024Q1 vs 2024Q2--2025Q1, actual labels', f"$\\hat\\delta={T['PS_D']}$; $b_{{\\mathrm D}}$: {T['PS_BD0']} $\\to$ {T['PS_BD1']}"),
        ('Same seasons, three quarters each', '2024Q2, Q4, 2025Q1 vs 2025Q4, 2026Q1, Q2', f"$\\hat\\delta={T['SE_D']}$"),
        ('Without 2025Q1', 'main specification', f"$\\hat\\delta={f2(N3['delta'])}$"),
        ('Cell-specific linear trends', 'removed within each period', f"$\\hat\\delta={f2(TR['delta'])}$"),
        ('Error variances by radiance quintile', 'hQML', f"$\\hat\\delta={T['HQ_D']}$"),
        ('District borders (abolished 1 July 2025)', 'links between districts of one old province', f"$b^0={T['DI_B0']}$; $\\hat\\delta_{{\\text{{district}}}}={T['DI_D']}$"),
        ('International borders (pre-reform)', 'Laos / Cambodia / China', f"$b={T['NAT_LAO']}$ / {T['NAT_KHM']} / {T['NAT_CHN']} (retained provincial: {T['NAT_R']})"),
        ('Leave one new province out', '23 merged provinces', f"$\\hat\\delta\\in[{T['LOO_MIN']},{T['LOO_MAX']}]$"),
        ('Rolling placebo dates, NO$_2$', f"{NF['n_fake']} dates, 8 pre and 3 post quarters", f"actual $\\hat\\delta={T['NF_D']}$, $p={T['NF_P']}$"),
        ('Specification curve', f"{T['SC_N3']} specifications with $\\ge3$ post quarters", f"$\\hat\\delta\\in[{T['SC_MIN']},{T['SC_MAX']}]$")]
T['DIAG_ROWS'] = '\n'.join(f'{a} & {b} & {c}\\\\' for a, b, c in diag)
# ---------- main document ----------
pre = lines(1, 36).replace('\\usepackage{setspace}', '\\usepackage{setspace}\n\\usepackage{xr}\n\\externaldocument{paperB_supplement}')
tp = lambda f: open(L + 'tpl_jors/' + f).read()
sec2 = lines(75, 127).replace('\\section{Border frictions}\\label{sec:border}', '\\section{Model and identification}\\label{sec:border}')
sec2 = sec2.replace('\\subsection{The boundary layer: an exact solution}', '\\subsection{Where a reform changes the equilibrium}')
ident = lines(190, 239)
app = '\\appendix\n\\section{Proofs}\\label{app:proofs}\n' + lines(477, 495) + '\n' + lines(520, 522) + '\n' + lines(535, 541)
bibv2 = [l for l in lines(543, 572).split('\n') if l.startswith('\\bibitem')]
newbib = {
 'Hess1965': r"\bibitem[Hess et~al.(1965)]{Hess1965} Hess, S. W., Weaver, J. B., Siegfeldt, H. J., Whelan, J. N., \& Zitlau, P. A. (1965). Nonpartisan political redistricting by computer. \emph{Operations Research}, \emph{13}(6), 998--1006. \url{https://doi.org/10.1287/opre.13.6.998}",
 'Mehrotra1998': r"\bibitem[Mehrotra et~al.(1998)]{Mehrotra1998} Mehrotra, A., Johnson, E. L., \& Nemhauser, G. L. (1998). An optimization based heuristic for political districting. \emph{Management Science}, \emph{44}(8), 1100--1114. \url{https://doi.org/10.1287/mnsc.44.8.1100}",
 'Ricca2013': r"\bibitem[Ricca et~al.(2013)]{Ricca2013} Ricca, F., Scozzari, A., \& Simeone, B. (2013). Political districting: From classical models to recent approaches. \emph{Annals of Operations Research}, \emph{204}(1), 271--299. \url{https://doi.org/10.1007/s10479-012-1267-2}",
 'KalcsicsRiosMercado2019': r"\bibitem[Kalcsics and R\'ios-Mercado(2019)]{KalcsicsRiosMercado2019} Kalcsics, J., \& R\'ios-Mercado, R. Z. (2019). Districting problems. In G. Laporte, S. Nickel, \& F. Saldanha da Gama (Eds.), \emph{Location Science} (2nd ed., pp. 705--743). Springer. \url{https://doi.org/10.1007/978-3-030-32177-2_25}",
 'DeFord2021': r"\bibitem[DeFord et~al.(2021)]{DeFord2021} DeFord, D., Duchin, M., \& Solomon, J. (2021). Recombination: A family of Markov chains for redistricting. \emph{Harvard Data Science Review}, \emph{3}(1). \url{https://doi.org/10.1162/99608f92.eb30390f}",
 'DebarsyLeSage2018': r"\bibitem[Debarsy and LeSage(2018)]{DebarsyLeSage2018} Debarsy, N., \& LeSage, J. P. (2018). Flexible dependence modeling using convex combinations of different types of connectivity structures. \emph{Regional Science and Urban Economics}, \emph{69}, 48--68. \url{https://doi.org/10.1016/j.regsciurbeco.2018.01.001}",
 'Behrens2012': r"\bibitem[Behrens et~al.(2012)]{Behrens2012} Behrens, K., Ertur, C., \& Koch, W. (2012). `Dual' gravity: Using spatial econometrics to control for multilateral resistance. \emph{Journal of Applied Econometrics}, \emph{27}(5), 773--794. \url{https://doi.org/10.1002/jae.1231}",
 'LeeYu2010': r"\bibitem[Lee and Yu(2010)]{LeeYu2010} Lee, L.-f., \& Yu, J. (2010). Estimation of spatial autoregressive panel data models with fixed effects. \emph{Journal of Econometrics}, \emph{154}(2), 165--185. \url{https://doi.org/10.1016/j.jeconom.2009.08.001}",
 'LinLee2010': r"\bibitem[Lin and Lee(2010)]{LinLee2010} Lin, X., \& Lee, L.-f. (2010). GMM estimation of spatial autoregressive models with unknown heteroskedasticity. \emph{Journal of Econometrics}, \emph{157}(1), 34--52. \url{https://doi.org/10.1016/j.jeconom.2009.10.035}",
 'LiuYang2015': r"\bibitem[Liu and Yang(2015)]{LiuYang2015} Liu, S. F., \& Yang, Z. (2015). Modified QML estimation of spatial autoregressive models with unknown heteroskedasticity and nonnormality. \emph{Regional Science and Urban Economics}, \emph{52}, 50--70. \url{https://doi.org/10.1016/j.regsciurbeco.2015.02.003}",
 'Gibson2020': r"\bibitem[Gibson et~al.(2020)]{Gibson2020} Gibson, J., Olivia, S., \& Boe-Gibson, G. (2020). Night lights in economics: Sources and uses. \emph{Journal of Economic Surveys}, \emph{34}(5), 955--980. \url{https://doi.org/10.1111/joes.12387}"}
allbib = bibv2 + list(newbib.values())
def bibfor(text):
    cited = set(k.strip() for grp in re.findall(r'\\cite[pt]?\*?(?:\[[^\]]*\])?\{([^}]*)\}', text) for k in grp.split(','))
    keep = [b for b in allbib if re.search(r'\]\{([^}]+)\}', b).group(1) in cited]
    missing = cited - {re.search(r'\]\{([^}]+)\}', b).group(1) for b in keep}; assert not missing, missing
    keep.sort(key=lambda l: re.sub(r'[^a-z]', '', l.split(']')[0].lower().replace("\\'", '')))
    return '\\begin{thebibliography}{99}\n' + '\n'.join(keep) + '\n\\end{thebibliography}\n\\end{document}\n'
body = '\n'.join([tp('A_front.tex'), '% ' + '=' * 70, sec2, ident, tp('C_est_inf.tex'), tp('D_app.tex'), tp('E_decision.tex'), app])
main = pre + body + '\n' + bibfor(body)
# ---------- supplement ----------
spre = lines(1, 36).replace('\\usepackage{setspace}', '\\usepackage{setspace}\n\\usepackage{xr}\n\\externaldocument{paperB_jors}\n\\renewcommand{\\thesection}{S\\arabic{section}}')
srows = '\n'.join(f"{d['c']} & {d['covmin']} & {d['lit']} & {len(d['post'])} & {d['cells']:,} & {f2(d['delta'])}\\\\".replace(',', '{,}', 1) for d in sorted(spec, key=lambda d: (d['covmin'], d['c'], d['lit'])))
sbody = ('\\title{Online Supplement to ``Evaluating Administrative Boundary Reforms with Spatial Interaction Models''}\n\\author{}\n\\date{}\n\\begin{document}\n\\maketitle\n'
         '\\section{The boundary layer on a lattice and difference-in-discontinuities}\\label{sup:layer}\n' + lines(129, 146) + '\n' + lines(147, 189) + '\n'
         '\\section{Segment-level estimation of $\\delta$}\\label{sup:segment}\n' + lines(241, 260) + '\n' + lines(265, 275) + '\n'
         + lines(300, 356) + '\n'
         '\\section{Reduced-form comovement and event study}\\label{sup:reduced}\n' + lines(384, 420).replace('\\subsection{Reduced form: comovement across borders}', '').replace('\\subsection{Event study}', '').replace('Section~\\ref{subsec:pooled}', 'Section~\\ref{sec:inf}') + '\n'
         '\\section{Specification curve}\\label{sup:spec}\nTable~\\ref{tab:spec} reports $\\hat\\delta$ (QML) for every combination of the log offset $c$, the minimum share of cells with data for a quarter to enter, and the radiance threshold for cells. With a coverage threshold of 0.9 only two post-reform quarters remain and the estimates vary widely.\n'
         '\\begin{table}[!htbp]\\centering\\small\n\\caption{Specification curve.}\\label{tab:spec}\n\\begin{tabular}{rrrrrr}\\toprule\n$c$ & coverage & radiance $>$ & post quarters & cells & $\\hat\\delta$\\\\\\midrule\n' + srows + '\\bottomrule\n\\end{tabular}\n\\end{table}\n'
         '\\section{Proofs of the supplementary results}\n' + lines(497, 518) + '\n' + lines(524, 533) + '\n')
supp = spre + sbody + bibfor(sbody)
for _ in range(2):
    for k, v in T.items(): main = main.replace(f'@@{k}@@', v); supp = supp.replace(f'@@{k}@@', v)
left = sorted(set(re.findall(r'@@[A-Z0-9_]+@@', main + supp))); assert not left, left
open(OUT + 'paperB_jors.tex', 'w').write(main); open(OUT + 'paperB_supplement.tex', 'w').write(supp)
for f in ('fig_contamination.pdf', 'fig_event_both.pdf'): os.system(f'cp {L}{f} {OUT}')
print('tokens', len(T), '| delta', T['RI_DHAT'], 'CI', T['RI_DLO'], T['RI_DHI'], 'p', T['RI_P'], '| MDE', T['MDE_ROW'])
