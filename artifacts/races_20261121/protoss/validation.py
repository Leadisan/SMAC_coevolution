from persistent import job,ProcessPoolExecutor
from experiment import HERE,native,register
import sys
sys.path.insert(0,str(native.ADAPTER))
from bridge.scenarios import generate_manifest,validate_manifest
if __name__=='__main__':
 s,arms,workers=sys.argv[1:];assert s=='W';m=generate_manifest(native.read(native.manifest('D'))['env_args'],192,260307000);validate_manifest(m);native.write(native.manifest(s),m)
 for pr in ('D','V','T','H','H2','H3','U'):
    other=native.read(native.manifest(pr))['episodes'];assert not {e['sc2_seed'] for e in other}.intersection(e['sc2_seed'] for e in m['episodes']);assert not {e['sha256'] for e in other}.intersection(e['sha256'] for e in m['episodes'])
 ids=[]
 for i,ep in enumerate(m['episodes'],1):
    team=ep['episode_config']['team_gen']['ally_team']
    if 'colossus' not in team and team.count('stalker')>=3:ids.append(i)
 for a in arms.split(','):
    if a!='four_unit':assert native.read(HERE/f'W_{a}_freeze.json')['arm_sha']==native.sha(native.arm_path(a))
 native.write(HERE/'W_opportunities.json',dict(total=192,eligible=ids,manifest=native.sha(native.manifest(s))));print('eligible',len(ids),flush=True)
 jobs=[(s,a,i) for i in ids for a in arms.split(',')]
 with ProcessPoolExecutor(int(workers)) as pool:
    for _ in pool.map(job,jobs):pass
 print('complete',len(jobs),flush=True)
