"""Index native action divergences and subsequent releases on all discordant core-policy development games."""
from collections import defaultdict,Counter
from pathlib import Path
import json
from learn import location,episode,frames
from decision import HERE,BASE,opening
from dispatch import gap
from hard600 import STAGES
ARMS=[BASE,'forward_model','screen_orbit'];LOCAL='shot_history_safe'
def next_window(t,j,actors):
    hi=min(len(t)-1,j+4);releases={a:[] for a in actors}
    for i in range(j,hi):
        f,z=t[i:i+2]
        for a in actors:
            u=f['allies'].get(a);v=z['allies'].get(a)
            if u and v and v[4]>max(0.,u[4]-8)+.3:releases[a].append(f['step'])
    return dict(horizon=hi-j,releases=releases,own_lives=len(t[hi]['allies']),own_hp=round(sum(x[2]+x[3] for x in t[hi]['allies'].values()),1))
def code(c):return 'move' if 2<=c<=5 else 'target' if c>=6 else 'stop'
def main():
    out=[];freq=Counter()
    for s in STAGES:
        for i in range(1,len(json.loads((HERE/'manifests'/(s+'.json')).read_text())['episodes'])+1):
            cp=location(s,LOCAL,i);ce=episode(cp);ct=None
            for arm in ARMS:
                p=location(s,arm,i);ep=episode(p)
                assert all(ce[k]==ep[k] for k in ('initial_state_sha256','scenario_sha256','sc2_seed'))
                if (ce['outcome']=='win')==(ep['outcome']=='win'):continue
                if ct is None:ct=frames(cp)
                ot=frames(p);direction='rescue' if ep['outcome']=='win' else 'cost'
                for j,(a,b) in enumerate(zip(ct,ot)):
                    assert all(a[k]==b[k] for k in ('step','before','masks','allies','visible_enemies'))
                    if a['actions']!=b['actions']:break
                else:raise ValueError(s,i,arm)
                u=a['allies'];vs=a['visible_enemies'];actors={f'u{k}':[v,w] for k,(v,w) in enumerate(zip(a['actions'],b['actions'])) if v!=w}
                info={}
                for k,(old,new) in actors.items():
                    unit=u[k];prev=vs.get('e'+str(old-6));after=vs.get('e'+str(new-6));pending=unit[4]<=8
                    info[k]=dict(kind=unit[0],own_hp=unit[2]+unit[3],shield=unit[3],cooldown=unit[4],old=old,new=new,
                        old_target_hp=prev[2]+prev[3] if prev else None,new_target_hp=after[2]+after[3] if after else None,
                        old_physical=(gap(unit,prev)<=.05) if prev else None,new_physical=(gap(unit,after)<=.05) if after else None,
                        enemy_cover=sum(gap(e,unit)<=.05 for e in vs.values()),ally_fire_same_target=sum(i!=int(k[1:]) and cmd==new for i,cmd in enumerate(b['actions'])) if after else None)
                    if len(actors)==1:
                        freq[(arm,unit[0],code(old),code(new),pending,direction)]+=1
                out.append(dict(panel=s,i=i,seed=ep['sc2_seed'],alternate=arm,direction=direction,step=a['step'],actors=info,allies=len(u),visible=len(vs),previous=a['actions'],alternative=b['actions'],
                    old_window=next_window(ct,j,actors),new_window=next_window(ot,j,actors),
                    original_replay=str((cp/'episode.SC2Replay').relative_to(HERE)),alternate_replay=str((p/'episode.SC2Replay').relative_to(HERE))))
    grouped={}
    for k,n in freq.items():
        key=k[:-1];grouped.setdefault(key,{})[k[-1]]=n
    ranked=sorted(grouped,key=lambda k:sum(grouped[k].values()),reverse=True)
    result=dict(baseline=LOCAL,native_comparisons=1800,scope='first action of a full-policy alternative; causal clues, not isolated one-action proofs',patterns=[dict(arm=k[0],kind=k[1],old=k[2],new=k[3],ready=k[4],**grouped[k]) for k in ranked],rows=out)
    (HERE/'reports/expanded600_discordant.json').write_text(json.dumps(result,indent=1));print('discordant',len(out),result['patterns'][:12])
if __name__=='__main__':main()
