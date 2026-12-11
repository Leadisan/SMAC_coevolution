"""Check cited case identities, outcomes and whether they satisfy the proposed gate."""
import csv
import json
import re
from learn import CYCLE, load_rows, matches, split

for n in (1,2):
    run=CYCLE/'learning'/f'round_{n:03d}'
    p=json.loads((run/'proposal.json').read_text())
    condition=json.loads((run/'policy.json').read_text())['clauses']
    rows={r['id']:r for r in load_rows(run)}
    product=[]
    for case in dict.fromkeys(re.findall(r'\b\d{8}:\d+\b',json.dumps(p))):
        r=rows[case];assert not split(r['seed'])
        product.append([case,r['immediate']['win'],r['delay']['win'],matches(r,p['clauses']),matches(r,condition),r['features']['target_distance'],r['features']['cd_loops']])
    with (run/'cited_cases.tsv').open('w') as out:
        w=csv.writer(out,delimiter='\t');w.writerow(('seed:step','now_win','delay_win','glm_gate','fitted_gate','target_distance','cooldown_remaining'));w.writerows(product)
