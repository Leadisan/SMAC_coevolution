from data import *
import datetime
if (D/'freeze_first.json').exists():raise RuntimeError('already frozen')
hashfile=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
m=read(D/'confirm.json')
local=[D/'frozen/r1/policy.py',D/'frozen/r1/shots.py',D/'frozen/r1/shot_17.npz',D/'shot_training.json',D/'confirm.json',D/'cycle.py']
oldnames=['candidate.py','forecast.py','lookahead.cpp','lookahead.so','policy.py','quorum.py','runner_skill.py','coord.py','dispatch.py','value.py','tree1.json','run.py']
rows=[]
for s in ('refine','blinddev'):
 rows.append([s,st(s,'forecast','salvo_edge_17')])
meta=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),primary='formal_r1',baseline='forecast',trained_seed=17,comparison='forecast and frozen predicted-volley selector on the same 300 unseen scenarios. Candidate, masks, weights, baseline, endpoints and seeds locked before consulting any formal outcomes. Includes all draws/timeouts.',trigger='Preserve original unless simultaneous expected attack landing, risk-weighted kills and overkill merit changing legal attacks; at most one original movement/stop action may change; Baneling continues frozen original.',dev_state_at_freeze=rows,near_nonaction='Sign of sparse development was positive in one batch. This is a mechanistic test with no precondition that its point estimate will improve, or exceed 0.8.',seeds=[m['episodes'][i]['sc2_seed'] for i in (0,99,100,199,200,299)],expected_trials=300,significance='exact two-sided paired McNemar; report Wilson 95% for win ratio, 3 seeds separately and pooled. Primary target at least 80 wins per 100 on every panel, record strict >80 separately.',sha256={str(p.relative_to(D.parents[2])):hashfile(p) for p in (*local,*(O/n for n in oldnames))})
(D/'freeze_first.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2));print(rows)
