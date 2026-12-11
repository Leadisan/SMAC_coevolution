from persistent import job,ProcessPoolExecutor
from experiment import HERE,ROOT,native,register
from handoff_features import accept
import sys
sys.path.insert(0,str(native.ADAPTER))
from bridge.scenarios import generate_manifest,validate_manifest
if __name__=='__main__':
 s=sys.argv[1];arms=sys.argv[2].split(',');workers=int(sys.argv[3]);assert s in ('X','Y')
 if s=='Y':
    m=generate_manifest(native.read(native.manifest('D'))['env_args'],224,260309000);validate_manifest(m);native.write(native.manifest(s),m)
    for pr in ('D','V','T','U','W','X','H','H2','H3'):
        old=native.read(native.manifest(pr))['episodes'];assert not {e['sc2_seed'] for e in old}.intersection(e['sc2_seed'] for e in m['episodes']);assert not {e['sha256'] for e in old}.intersection(e['sha256'] for e in m['episodes'])
 else:m=native.read(native.manifest(s))
 arm='supported_cover';register(arm,'supported_cover.py',[HERE/n for n in ('anchor.py','micro.py','cover_features.py','handoff_features.py')]+[ROOT/'artifacts/curriculum_20261120/group/group_policy.py'])
 ids=[i for i,ep in enumerate(m['episodes'],1) if 'colossus' not in ep['episode_config']['team_gen']['ally_team']]
 native.write(HERE/f'{s}_support_freeze.json',{'arm_sha':native.sha(native.arm_path(arm)),'incumbent_sha':native.sha(native.arm_path('learned_cover')),'manifest':native.sha(native.manifest(s)),'scenes':ids,'condition':'Original learned-cover in all initial giant rosters, including after giant death. Only for an initially non-giant roster: at first actual tether toggle, accept iff actor cooldown<=8 and best candidate pursuer has one or two teammates with a legal attack command. No retuning between X and Y. Native full paired outcomes for all no-giant initial rosters.'})
 print('eligible',len(ids),'of',len(m['episodes']),flush=True)
 jobs=[(s,a,i) for i in ids for a in arms]
 with ProcessPoolExecutor(workers) as pool:
    for _ in pool.map(job,jobs):pass
 print('complete',len(jobs),flush=True)
