from concurrent.futures import ProcessPoolExecutor
from formal import native,HERE,MAIN,process
if __name__=='__main__':
    name='X'
    src=MAIN/'manifests'/f'{name}.json';dest=native.manifest(name)
    if not dest.exists():dest.symlink_to(src)
    eps=native.read(src)['episodes']
    ids=[i for i,v in enumerate(eps,1) if 'stalker' in v['episode_config']['team_gen']['ally_team'] and 'colossus' not in v['episode_config']['team_gen']['ally_team']]
    native.write(HERE/'validation_choice_X.json',{'mode':'each_choice','arm_sha':native.sha(native.arm_path('each_choice')),'manifest_sha':native.sha(src),'eligible':ids,'reason':'First validation of the individual one-order correction per Stalker on a second set. Compare native archive and each_choice on every eligible X opening; both native traces, four_unit is externally available. No X action of this skill used previously.'})
    with ProcessPoolExecutor(4) as p:list(p.map(process,[(name,a,i) for i in ids for a in ('archive','each_choice')]))
