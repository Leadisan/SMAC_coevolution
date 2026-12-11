from persistent import job,ProcessPoolExecutor
from experiment import HERE,native
from handoff_features import accept
model=native.read(HERE/'cover_model.json');rule=model['selection']['rule'];jobs=[];scenes={}
for s,rows in model['rows'].items():
 active=[r for r in rows if r['features'] and accept(rule,r['features'])];discordant=[r for r in active if (r['branch']=='win')!=(r['base']=='win')];controls=[]
 for outcome in ['win','loss','draw']:
    controls.extend(r for r in [next((r for r in active if r['branch']==r['base']==outcome),None)] if r)
 scenes[s]={'all_discordant':[r['scene'] for r in discordant],'matched_control_examples':[r['scene'] for r in controls]}
 for r in discordant+controls:jobs.extend((s,a,r['scene']) for a in ['one_tether','omit_tether'])
if __name__=='__main__':
 native.write(HERE/'cover_intervention_set.json',scenes);print(scenes,flush=True)
 with ProcessPoolExecutor(3) as pool:
    for _ in pool.map(job,jobs):pass
 print('complete',len(jobs),flush=True)
