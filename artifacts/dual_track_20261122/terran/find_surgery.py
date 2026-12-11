from audit import HERE,read,write,get_trace
from features import in_range,action_target
from pathlib import Path
DEVELOPMENT=HERE/'games/Dev/join_line'
def opportunities(trace):
    for step in range(1,len(trace)):
        f=trace[step];last=trace[step-1]
        own=f['allies'];foe=f['enemies'];cmd=f['actions'];masks=f['masks']
        for a,u in own.items():
            i=int(a[1:]);x=action_target(cmd[i])
            if u[0]==54 or u[3]>8 or x not in foe or foe[x][0]==54 or not in_range(u,foe[x]):continue
            for b,v in own.items():
                j=int(b[1:]);background=cmd[j]
                if b==a or v[0]==54 or v[3]>8 or background==cmd[i] or not masks[i][background] or not masks[j][cmd[i]] or not in_range(v,foe[x]):continue
                if background>=6:
                    y=action_target(background)
                    if y not in foe or foe[y][0]==54 or not in_range(u,foe[y]) or not in_range(v,foe[y]):continue
                for e,g in foe.items():
                    move=6+int(e[1:])
                    if g[0]==54 or e==x or move==background or not masks[i][move] or not masks[j][move] or not in_range(u,g) or not in_range(v,g):continue
                    partner=None
                    for h,w in own.items():
                        if h in (a,b) or w[0]==54 or h not in last['allies']:continue
                        k=int(h[1:]);released=w[3]>max(0,last['allies'][h][3]-8)+.5
                        if released and action_target(last['actions'][k])==e and w[3]>8:
                            partner=h;break
                    yield dict(step=step+1,owner=a,alternative_owner=b,old_target=x,new_target=e,
                               previous_shooter=partner,background=background,orders=cmd,old_hp=foe[x][2],new_hp=g[2],
                               masks={p:[h for h,m in enumerate(masks[int(p[1:])]) if m] for p in (a,b)},
                               ally_state={p:own[p] for p in (a,b)},enemy_state={p:foe[p] for p in (x,e)})
def main():
    records=[]
    old=HERE.parents[1]/'cycle_20261122/terran'
    sources=[('Dev', HERE/'panels/Dev.json',HERE/'games/Dev')]
    sources.extend((split,old/'panels'/(split+'.json'),old/'games'/split) for split in ('R3','R4','R5'))
    for split,panel_file,directory in sources:
        panel=read(panel_file)
        for idx,ep in enumerate(panel['episodes'],1):
            med='medivac' in ep['episode_config']['team_gen']['ally_team']
            candidates=['join_line'] if med else ['join_line','support_shot','champ']
            dirs=[directory/arm/f'{idx:03}' for arm in candidates]
            source=next((d for d in dirs if (d/'result.json').exists()),None)
            if source is None:continue
            r=read(source/'result.json');points=list(opportunities(get_trace(source/'trace.json.gz')))
            if not points:continue
            options=[v for v in points if v['previous_shooter']]
            result=min(options or points,key=lambda r:(r['background'] in (2,3,4,5),r['step']))
            records.append(dict(seed=r['seed'],episode=ep,old=r['outcome'],source=str(source),**result))
    choose=[]
    for has_win in (False,True):
        subset=[v for v in records if (v['old']=='win')==has_win]
        if subset:
            subset.sort(key=lambda v:(v['previous_shooter'] is None, v['new_hp']>2*10, v['seed'],v['step']))
            choose.append(subset[0])
    return records,choose
if __name__=='__main__':
    all_cases,chosen=main()
    write('surgery_candidates.json',all_cases)
    write('surgery_cases.json',chosen)
    for q in chosen:print({k:v for k,v in q.items() if k not in ('episode','masks','enemy_state','ally_state')})
