from history import *
if __name__=='__main__':
 jobs=[]
 for s in ('D','V'):
    m=native.read(OLD/f'manifests/{s}.json');dest='arch_'+s;native.write(native.manifest(dest),m)
    for i,e in enumerate(m['episodes'][:40],1):
        if 'stalker' in e['episode_config']['team_gen']['ally_team']:jobs.extend((dest,a,i) for a in ('protected_shot','pair_release','rare_retap'))
 print('natural training arms',len(jobs),flush=True);run(jobs,5)
