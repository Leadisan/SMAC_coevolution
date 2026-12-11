from audit import *
from public import *
from role_audit import enemy_remaining,DEC
import mpyq
def death_times(ep):
    arc=mpyq.MPQArchive(ep['replay']);units={};out=[]
    for ev in DEC.decode_replay_tracker_events(arc.read_file('replay.tracker.events')):
        k=ev.get('m_unitTagIndex'),ev.get('m_unitTagRecycle');typ=ev['_event']
        if typ.endswith('UnitBornEvent') and ev.get('m_unitTypeName',b'') in (b'Zealot',b'Stalker',b'Colossus'):units[k]=[ev['m_controlPlayerId'],ev['m_unitTypeName'].decode()]
        if typ.endswith('UnitDiedEvent') and k in units:
            team,kind=units[k];out.append(dict(loop=ev['_gameloop'],side='ally' if team==1 else 'enemy',type=kind))
    return out
def timeline(e,tr):
    out=[]
    for i in range(11,min(34,len(tr)-1)):
        r,n=tr[i:i+2];a='u3';u=r['allies'].get(a);fo=r['visible_enemies'];e0=fo.get('e0');v=n['allies'].get(a)
        if not u:break
        fired=v is not None and v[4]>max(0,u[4]-8)+.5;remain=enemy_remaining(e,n['step']);en_hp=sum(total(x) for x in n['visible_enemies'].values()) if len(n['visible_enemies'])==remain else None
        out.append(dict(step=r['step'],action=r['actions'][idx(a)],position=u[1],distance_to_e0=round(dist(u[1],e0[1]),3) if e0 else None,direct_e0=legal(r,a,'e0') if e0 else None,observed_own_shot=bool(fired),own_hp=total(v) if v else 0.,team_hp_end=sum(total(x) for x in n['allies'].values()),enemy_hp_end=en_hp))
    return out
if __name__=='__main__':
 old,bt=fetch('arch_V','protected_quorum',16,True);new,nt=fetch('arch_V','unit_3',16,True);assert old['initial_state_sha256']==new['initial_state_sha256']
 b=timeline(old,bt);c=timeline(new,nt);o=dict(seed=old['sc2_seed'],base=old['outcome'],new=new['outcome'],base_replay=old['replay'],new_replay=new['replay'],base_steps=b,new_steps=c,base_deaths=death_times(old),new_deaths=death_times(new));native.write(HERE/'reports'/'u3_after_step12.json',o)
 for r,v in zip(b,c):
    if r['step']<=23:print(r['step'],[r[k] for k in ['action','direct_e0','observed_own_shot','team_hp_end','enemy_hp_end']],[v[k] for k in ['action','direct_e0','observed_own_shot','team_hp_end','enemy_hp_end']])
 print('old',o['base_deaths'][:4],'new',o['new_deaths'][:4])
