from persistent import job,ProcessPoolExecutor
from experiment import native,HERE,register
import math,sys
sys.path.insert(0,str(native.ADAPTER))
from bridge.scenarios import generate_manifest,validate_manifest
if __name__=='__main__':
 s='U';arm='compact_fan'
 ref=native.read(native.manifest('D'))
 m=generate_manifest(ref['env_args'],320,260306000);validate_manifest(m);native.write(native.manifest(s),m)
 shared=set()
 for prior in ('D','V','T','H','H2','H3'):
    manifest=native.read(native.manifest(prior));shared.update((x['sc2_seed'],x['sha256']) for x in manifest['episodes'])
 assert not {i for i,h in shared}.intersection(ep['sc2_seed'] for ep in m['episodes']) and not {h for i,h in shared}.intersection(ep['sha256'] for ep in m['episodes'])
 register(arm,'compact_fan.py',[HERE/n for n in ['fan.py','micro.py','pathing.py']])
 ids=[]
 for i,ep in enumerate(m['episodes'],1):
    units=ep['episode_config']['team_gen']['ally_team'];pos=ep['episode_config']['ally_start_positions']['item']
    if 'colossus' not in units and units.count('stalker')>=3 and max(math.dist(p,q) for p in pos for q in pos)<=6:ids.append(i)
 native.write(HERE/'U_compact_freeze.json',{'arm':arm,'arm_sha':native.sha(native.arm_path(arm)),'manifest_sha':native.sha(native.manifest(s)),'total_generated':len(m['episodes']),'eligible_scenes':ids,'test':'All naturally eligible compact 3+ stalker/no colossus rosters in 320 independent starts. Primary paired wins, keep all losses/ties. U is prospective after post-hoc inspection of D/V/T. No change of H2/H3. Original and candidate both actually simulated.'})
 print('eligible',len(ids),'of',len(m['episodes']),flush=True)
 jobs=[(s,a,i) for i in ids for a in ('four_unit',arm)]
 with ProcessPoolExecutor(6) as pool:
    for _ in pool.map(job,jobs):pass
 print('complete',len(jobs),flush=True)
