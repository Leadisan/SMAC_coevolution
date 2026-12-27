"""Short factual trace and outcome tables for an adverse example. Read only the paired dev pilot."""
from pathlib import Path
from collections import Counter
import json
HERE=Path(__file__).resolve().parent
RUN=HERE.parents[1]/'runs/bicoskill_v14_1m_s7100'
def read(f):return json.loads(f.read_bytes())
pilot=read(HERE/'pilot_read.json')
r,=[x for x in pilot['rowsD'] if x['s']==7200 and x['k']=='a']
assert r['metric']=='survival'
good=[c for c in r['cases'] if c['delta']>1e-6]
out=Counter(x['out'] for x in good)
series={}
for k in ['ref_tag','tag']:
    assert '_dev_pilot2_' in r[k]
    e=read(RUN/'jobs'/r[k]/'result.json')['episodes'][16]
    u=e['planner_telemetry']
    series[k]=dict(case=e['case_id'],seed=e['seed'],initial=e['initial_state_hash'],won=e['won'],
        roster=u['roster'],opening=u['opening_cell'],first_loss=u['first_loss'],frames=[
            {j:v[j] for j in ['step','obs','prefix','hp','roles','commands','joint','legal','ready','types']} for v in u['trace'][4:17]])
a,b=series.values()
assert a['case']==b['case'] and a['seed']==b['seed'] and a['initial']==b['initial']
assert a['won']==1 and b['won']==0
assert a['frames'][2]['obs']==b['frames'][2]['obs'] and a['frames'][2]['prefix']==b['frames'][2]['prefix']
res=dict(summary=dict(better=len(good),outcomes=dict(out),joint_down=sum(x['reach']<0 for x in good),
                      peers_down=sum(x['others']<0 for x in good)),
         reference=r['ref_tag'],candidate=r['tag'],series=series)
(HERE/'s7200_example.json').write_text(json.dumps(res,indent=2))
print(res['summary'])
