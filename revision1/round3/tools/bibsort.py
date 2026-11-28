"""Reorder the bibitems of the manuscript by first citation (MDPI numeric order). Fails on cited keys without bibitem."""
import re, sys
p = sys.argv[1]; s = open(p).read(); a = s.index(r'\begin{thebibliography}{999}') + len(r'\begin{thebibliography}{999}'); b = s.index(r'\end{thebibliography}')
items = re.split(r'\n(?=\\bibitem\{)', s[a:b].strip('\n')); d = {re.match(r'\\bibitem\{([^}]*)\}', x).group(1): x for x in items}
order = []
for m in re.finditer(r'\\cite\{([^}]*)\}', s[:s.index(r'\begin{thebibliography}')]):
    for k in m.group(1).split(','):
        k = k.strip()
        if k not in order: order.append(k)
miss = [k for k in order if k not in d]; unc = [k for k in d if k not in order]
assert not miss, ('cited without bibitem', miss)
if unc: print('warning, uncited bibitems kept at end:', unc)
s = s[:a] + '\n' + '\n'.join(d[k] for k in order + unc) + '\n' + s[b:]; open(p, 'w').write(s); print('bibitems', len(order) + len(unc))
