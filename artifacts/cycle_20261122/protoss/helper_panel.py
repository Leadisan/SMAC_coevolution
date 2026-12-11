from study import *
if __name__=='__main__':
 jobs=[]
 for s,n in [('arch_D',42),('arch_V',42),('learn',48)]:
    manifest=native.read(native.manifest(s))
    for i,ep in enumerate(manifest['episodes'][:n],1):
        team=ep['episode_config']['team_gen']['ally_team']
        if team.count('stalker')>=2:jobs.extend((s,a,i) for a in ('help_follow','help_pulse'))
 run(jobs,5)
