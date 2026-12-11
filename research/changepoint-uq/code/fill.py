"""Insert the four-case and R outputs verbatim into report/index.html placeholders."""
import json, re, sys
import os
here = os.path.dirname(os.path.abspath(__file__))
root = os.path.join(here, '..', 'results')     # out_cases.txt, out_repro2.txt
page = os.path.join(here, '..', 'report', 'index.html')   # a copy of the page template with %%...%% placeholders
rows = []
for line in open(f'{root}/out_cases.txt'):
    m = re.match(r'^(brief|detectable) \(.*?\)\s+(\d)\s+(known B|estimated B|raw returns) \|\s+(\d+)\s+(\d+) \|\s+([\d.]+)\s+([\d.]+)\s+([\d.]+) \|\s+(\S+)\s+([\d.]+)', line)
    if m:
        loc = None if m[9] == 'nan' else float(m[9])
        rows.append([m[1], int(m[2]), m[3], int(m[4]), int(m[5]), float(m[6]), float(m[7]), float(m[8]), loc, float(m[10])])
assert len(rows) == 18, len(rows)
truth = {1: 'none', 2: 'none (factor vol ×2.5 at 1500)', 3: '1500', 4: '1000, 2000'}
rr = []
for line in open(f'{root}/out_repro2.txt'):
    m = re.match(r'^case (\d) \| fvar.seg common: \[(.*?)\] idio: \[(.*?)\] \((\d+)s\) \| WBSIP.cov raw: \[(.*?)\] residuals\(known B\): \[(.*?)\] \((\d+)s\)', line)
    if m:
        c = int(m[1]); e = lambda s: s.replace(',', ', ') or 'none'
        rr.append([c, truth[c], e(m[2]), e(m[3]), e(m[5]), e(m[6])])
s = open(page).read()
s = s.replace('%%CASES%%', json.dumps(rows))
s = s.replace('%%RCASES%%', json.dumps(rr))
s = s.replace('%%CASESNOTE%%', json.dumps(sys.argv[1] if len(sys.argv) > 1 else ''))
s = s.replace('%%RNOTE%%', json.dumps(sys.argv[2] if len(sys.argv) > 2 else ''))
open(page, 'w').write(s)
print(len(rows), 'case rows;', len(rr), 'R rows')
