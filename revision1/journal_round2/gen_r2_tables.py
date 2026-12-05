"""Second revision (minor, 2026-12-05): Supplementary Tables S47 (threshold-selection grid) and S48 (5 vs 20 seeds).
Reads ../results (raw runs of this repository); writes r2_supp_tables.tex next to this script. Plain Python (no pandas)."""
import json, glob, itertools, os, statistics as st
HERE = os.path.dirname(os.path.abspath(__file__)); R = os.path.join(HERE, '..', 'results') + '/'
def m(x): return sum(x) / len(x)
def f(x): return ('%+.1f' % x).replace('-', '$-$')
out = []
# ---- S47: selection grid (METR-LA, seeds 100-101, 40% attackers), same arithmetic as rev1/src/pick_norm.py
rows = [json.loads(l) for l in open(R + 'norm_tune.jsonl')]
K = ('rmse_event_honest', 'rmse_all_honest')
fa = [r for r in rows if r['method'] == 'fedavg' and r['condition'] == 'clean']
base = [m([m([r[k] for r in fa if r['attack'] == a]) for a in ('hide', 'exagg')]) for k in K]
def h(r): return (max(r[K[0]] / base[0], r[K[1]] / base[1]) - 1) * 100
g = {}
for r in rows:
    if r['method'] == 'probe2': g.setdefault((r['delta'], r['tau'], r['attack'], r['condition']), {})[r['seed']] = h(r)
pairs = sorted({(k[0], k[1]) for k in g}); res = {}
for d, t in pairs:
    worst = max(m(list(g[(d, t, 'hide', 'atk')].values())), m(list(g[(d, t, 'exagg', 'atk')].values())))
    clean = m([m(list(g[(d, t, a, 'clean')].values())) for a in ('hide', 'exagg')]); res[(d, t)] = (worst, clean)
ok = {p: v for p, v in res.items() if v[1] <= 3.0}; best = min(v[0] for v in ok.values())
cand = sorted(p for p, v in ok.items() if v[0] <= best + 1.0); sel = cand[-1]
spread = [abs(v[100] - v[101]) for k, v in g.items() if k[3] == 'atk' and (k[0], k[1]) in cand]
out += [r'\subsection*{\revb{Threshold selection and number of seeds (second revision)}}',
        r'\revb{Table~S47 lists the selection data behind $\delta$ and $\tau$. %d of the %d pairs lie within the one-point tolerance of the rule; their worst-case harms span %.2f percentage points, while the two selection seeds of these pairs differ by a median of %.2f points (maximum %.1f). Table~S48 compares the five reporting seeds with the 20-seed extension at 60\%% attackers.}' % (len(cand), len(pairs), max(res[p][0] for p in cand) - min(res[p][0] for p in cand), st.median(spread), max(spread)), '',
        r'\begin{table}[H]', r'\color{red}',
        r"\caption{\color{red}Threshold-selection data (METR-LA, selection seeds 100 and 101, 40\% attackers, per-step score of Equation (1)): harm, \%, of two-sided Probe-Trust. Worst: larger of the two attacks after averaging over the seeds. Clean: mean harm of attack-free runs. ``Yes'': within one percentage point of the best worst value. The rule fixed in advance takes the largest $\delta$, then the largest $\tau$, among the marked pairs. $^{a}$Pair used in the paper. $^{b}$Pair chosen by the tie-break.}\label{tab:r2_select}",
        r'\centering\footnotesize', r'\begin{tabular}{cccccccc}', r'\toprule',
        r'$\delta$ ($\sigma$) & $\tau$ ($\sigma$) & Hide, seed 100 / 101 & False cong., seed 100 / 101 & Worst & Clean & Within tolerance \\', r'\midrule']
for d, t in pairs:
    hs = g[(d, t, 'hide', 'atk')]; es = g[(d, t, 'exagg', 'atk')]; w, c = res[(d, t)]
    mark = '$^{a}$' if (d, t) == (0.5, 0.1) else ('$^{b}$' if (d, t) == sel else '')
    out.append(r'%g%s & %g & %s / %s & %s / %s & %s & %s & %s \\' % (d, mark, t, f(hs[100]), f(hs[101]), f(es[100]), f(es[101]), f(w), f(c), 'yes' if (d, t) in cand else ''))
out = [x.replace('{cccccccc}', '{ccccccc}') for x in out]
out += [r'\bottomrule', r'\end{tabular}', r'\end{table}', '']
# ---- S48: 5 vs 20 seeds at 60% attackers
def read(p):
    o = []
    for fn in sorted(glob.glob(R + p)):
        for l in open(fn): r = json.loads(l); r['bad'] = round(r['bad'], 2); o.append(r)
    return o
F = read('final_[mp]*.jsonl'); P4 = read('rev_P4_*.jsonl'); AB = read('abl_*.jsonl')
B = {}
for ds in ('metr_la', 'pems_bay', 'pemsd7m'):
    c = [r for r in F if r['dataset'] == ds and r['condition'] == 'clean' and r['method'] == 'fedavg']; B[ds] = [m([r[k] for r in c]) for k in K]
def hh(r): b = B[r['dataset']]; return (max(r[K[0]] / b[0], r[K[1]] / b[1]) - 1) * 100
M = ('fedavg', 'median', 'fltrust', 'probe2', 'probe2_rel'); A = ('hide', 'exagg', 'bias')
cells, seen = {}, set()
for r in P4 + AB + F:
    if r['condition'] != 'atk' or r['bad'] != 0.6 or r['attack'] not in A or r['method'] not in M: continue
    key = (r['dataset'], r['attack'], r['method'], r['seed'])
    if key in seen: continue
    seen.add(key); cells.setdefault(key[:3], {})[r['seed']] = hh(r)
DSN = {'metr_la': 'METR-LA', 'pems_bay': 'PEMS-BAY', 'pemsd7m': 'PeMS-D7(M)'}; AN = {'hide': 'hide', 'exagg': 'false cong.', 'bias': 'bias'}
MN = {'fedavg': 'FedAvg', 'median': 'Median', 'fltrust': 'FLTrust', 'probe2': 'Probe-Trust', 'probe2_rel': 'Cohort-relative'}
out += [r'\begin{table}[H]', r'\color{red}',
        r'\caption{\color{red}Five against 20 seeds at 60\% attackers: harm, \%. Median over seeds 0--4 (as in the main tables) and over seeds 0--19, interquartile range over the 20 seeds, and the share of all 15,504 five-seed subsets of the 20 seeds whose median falls on the same side of the 10\% limit of H1 as the 20-seed median. Same runs as the 20-seed paragraph of Section~6.}\label{tab:r2_seeds}',
        r'\centering\footnotesize', r'\begin{tabular}{lllrrrr}', r'\toprule',
        r'Dataset & Attack & Rule & 5 seeds & 20 seeds & IQR (20) & Same verdict \\', r'\midrule']
agree = 0; stats = []
for ds in ('metr_la', 'pems_bay', 'pemsd7m'):
    for a in A:
        for meth in M:
            v = cells[(ds, a, meth)]; assert len(v) == 20, (ds, a, meth, len(v))
            s5 = [v[i] for i in range(5)]; s20 = list(v.values()); m5, m20 = st.median(s5), st.median(s20); q = st.quantiles(s20, n=4)
            share = sum((st.median(c) <= 10) == (m20 <= 10) for c in itertools.combinations(s20, 5)) / 15504
            agree += (m5 <= 10) == (m20 <= 10); stats.append((ds, a, meth, m5, m20, q[2] - q[0], share))
            out.append(r'%s & %s & %s & %s & %s & %.1f & %.2f \\' % (DSN[ds], AN[a], MN[meth], f(m5), f(m20), q[2] - q[0], share))
out += [r'\bottomrule', r'\end{tabular}', r'\end{table}']
open(os.path.join(HERE, 'r2_supp_tables.tex'), 'w').write('\n'.join(out) + '\n')
pt = [s for s in stats if s[2] == 'probe2']
print('S47 candidates', cand, 'selected', sel, 'best', round(best, 2))
print('S48 same verdict', agree, '/', len(stats), '| PT max |m5-m20|', round(max(abs(s[3] - s[4]) for s in pt), 1))
print('fragile', [(s[0], s[1], s[2], round(s[4], 1), round(s[6], 2)) for s in stats if s[6] < 0.95])
for meth in M: print(meth, 'IQR median', round(st.median([s[5] for s in stats if s[2] == meth]), 1))
