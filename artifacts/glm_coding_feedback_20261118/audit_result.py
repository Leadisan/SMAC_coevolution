from pathlib import Path
import sys,json
out=Path(__file__).resolve().parent;root=out.parents[1];sys.path.insert(0,str(root))
from hierarchical_coevolution.runtime import choose
def read(p):return json.loads(p.read_text())
p=root/'artifacts/coevolution_start_v2_20261116';base=p/'development/B';new=out/'retest'
ea,eb=[read(x/'episodes.json') for x in (base,new)]
assert len(ea)==len(eb)==8 and read(new/'summary.json')['status']=='complete'
assert len(list((new/'replays').glob('*.SC2Replay')))==8
a,b=[read(x/'run.json') for x in (base,new)]
for k in ['manifest_sha256','skill_source_hashes','env_args','skill_parameters','source_hashes','observation_protocol','versions']:assert a[k]==b[k],k
plans=[read(p/'plans/initial.json'),read(out/'candidate.json')]
def scan(d,j):
 rows={}
 for line in (d/'events.jsonl').open():
  e=json.loads(line);c=e.get('coevolution')
  if e['event']!='skill_step' or not c or not c['decision_boundary']:continue
  choices=[choose(q,c['features'])[0] for q in plans];assert c['choice']==choices[j]
  i=e['episode'];rows.setdefault(i,[]).append((e['step'],choices[0]!=choices[1],c['choice']))
 return rows
t,u=scan(base,0),scan(new,1);rows=[]
for a,b in zip(ea,eb):
 assert all(a[k]==b[k] for k in ('episode','scenario_sha256','initial_state_sha256'))
 i=a['episode'];rows.append(dict(game=i,before=a['outcome'],after=b['outcome'],steps_before=a['steps'],steps_after=b['steps'],selector_changes_at_old_states=sum(v[1] for v in t[i]),selector_changes_at_new_states=sum(v[1] for v in u[i])))
d=dict(complete=True,rows=rows,before_wins=sum(r['before']=='win' for r in rows),after_wins=sum(r['after']=='win' for r in rows),promoted=False,feedback_exposed=True)
(out/'paired_result.json').write_text(json.dumps(d,indent=2));print(d)
