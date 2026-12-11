from study import *
if __name__=='__main__':
 ss,arms,filt,workers=sys.argv[1:];jobs=[]
 for n in ss.split(','):
    historic=n in ('D','V','X','Y');s='arch_'+n if historic else n
    if historic:native.write(native.manifest(s),native.read(OLD/f'manifests/{n}.json'))
    m=native.read(native.manifest(s));ids=[]
    for i,ep in enumerate(m['episodes'],1):
        team=ep['episode_config']['team_gen']['ally_team'];pos=ep['episode_config']['ally_start_positions']['item'];scattered=max(math.dist(p,q) for p in pos for q in pos)>6
        if filt=='ranged' and not ('colossus' not in team and team.count('stalker')>=4 and scattered):continue
        if filt=='giant' and 'colossus' not in team:continue
        if filt=='nogiant' and 'colossus' in team:continue
        ids.append(i);jobs.extend((s,a,i) for a in arms.split(','))
    print(s,len(ids),flush=True)
 run(jobs,int(workers))
