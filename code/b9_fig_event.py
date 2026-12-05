"""Paper B: two-panel event-study figure (night lights, NO2) from the b5_event_sar.py JSON outputs -> ../latex/fig_event_both.pdf"""
import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
specs = [('../results/event_sar_c0.5_lit0.0_cov0.8.json', 'Night lights (0.05-degree cells)'), ('../results/event_sar_no2_c0.0_lit0.0_cov0.8.json', 'Tropospheric NO$_2$ (0.1-degree cells)')]
fig, axes = plt.subplots(2, 1, figsize=(7.2, 6.2))
for ax, (f, title) in zip(axes, specs):
    d = json.load(open(f)); Q = d['quarters']; e = d['event_study']
    qs = [q for q in Q if e['coef'][q] is not None]; x = np.array([Q.index(q) for q in qs])
    y = np.array([e['coef'][q] for q in qs]); lo = np.array([e['ci95'][q][0] for q in qs]); hi = np.array([e['ci95'][q][1] for q in qs])
    ax.axhline(0, color='0.6', lw=0.8); k = Q.index('2025Q2'); ax.axvspan(k - 0.5, k + 0.5, color='0.9', lw=0); ax.axvline(k + 0.5, color='0.35', ls='--', lw=0.8)
    ax.vlines(x, lo, hi, color='#3a6ea5', lw=1.4); ax.plot(x, y, 'o', color='#3a6ea5', ms=4)
    step = 1 if len(Q) < 20 else 2
    ax.set_xticks(range(0, len(Q), step)); ax.set_xticklabels(Q[::step], rotation=60, fontsize=7); ax.tick_params(axis='y', labelsize=7)
    ax.set_title(title, fontsize=9, loc='left'); ax.set_ylabel('Dissolved minus retained', fontsize=8); [ax.spines[s].set_visible(False) for s in ('top', 'right')]
    ax.set_xlim(-0.7, len(Q) - 0.3)
fig.tight_layout(); fig.savefig('../latex/fig_event_both.pdf'); fig.savefig('../results/fig_event_both.png', dpi=130)
