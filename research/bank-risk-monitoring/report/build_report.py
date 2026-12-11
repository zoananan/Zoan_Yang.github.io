"""Build report/index.html from template.html by inserting the simulation results.
Usage (from this folder): python3 build_report.py
"""
import os
here = os.path.dirname(os.path.abspath(__file__))
res = os.path.join(here, '..', 'results')
s = open(os.path.join(here, 'template.html')).read()
for key, name in [('__DA__', 'out_bank_designA.json'), ('__DB__', 'out_bank_designB.json'), ('__CH__', 'chart_data.json')]:
    data = open(os.path.join(res, name)).read()
    assert '</script' not in data
    s = s.replace(key, data)
open(os.path.join(here, 'index.html'), 'w').write(s)
print('wrote index.html,', len(s), 'characters')
