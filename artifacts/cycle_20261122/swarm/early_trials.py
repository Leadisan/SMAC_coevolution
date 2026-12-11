from warm_replay import block,ProcessPoolExecutor,HERE,native
import json,sys
cases=json.loads((HERE/'credit_cases.json').read_bytes())['cases']
arms=['credit_first','credit_delete','credit_hydra','credit_ling','credit_bane']
jobs=[('X',a,i) for i in cases for a in arms if not (native.gpath('X',a,i)/'result.json').exists()]
with ProcessPoolExecutor(7) as p:list(p.map(block,[jobs[i:i+6] for i in range(0,len(jobs),6)]))
