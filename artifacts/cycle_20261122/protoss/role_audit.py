"""Role-bound realized movement, fire support, and full-health accounting in held common prefixes."""
from audit import *
from public import *
from collections import Counter
import mpyq
from s2protocol import versions
DEC=versions.build(75689)
def enemy_remaining(ep,step):
 arc=mpyq.MPQArchive(ep['replay']);units={};dead=0
 for ev in DEC.decode_replay_tracker_events(arc.read_file('replay.tracker.events')):
    k=(ev.get('m_unitTagIndex'),ev.get('m_unitTagRecycle'));typ=ev['_event']
    if typ.endswith('UnitBornEvent') and ev.get('m_unitTypeName',b'') in (b'Zealot',b'Stalker',b'Colossus'):units[k]=ev['m_controlPlayerId']
    if typ.endswith('UnitDiedEvent') and units.get(k)==2 and max(1,math.ceil((ev['_gameloop']-2)/8))<step:dead+=1
 assert sum(v==2 for v in units.values())==5;return 5-dead

def window(ep,rows,j,k,a,e,b):
 sub=rows[j:k+1];last=sub[-1];h=lambda v:sum(w[2]+w[3] for w in v.values());own_fires=ally_fires=ally_targeted=0
 for x,y in zip(sub,sub[1:]):
    for u in [a,b]:
        if u not in x['allies'] or u not in y['allies']:continue
        shot=y['allies'][u][4]>max(0.,x['allies'][u][4]-8)+.5
        if u==a:own_fires+=shot
        else:ally_fires+=shot;ally_targeted+=bool(shot and x['actions'][idx(b)]==6+idx(e))
 return dict(front_alive=a in last['allies'],team_hp=h(last['allies']),front_hp=total(last['allies'][a]) if a in last['allies'] else 0.,foe_hp=h(last['visible_enemies']) if len(last['visible_enemies'])==enemy_remaining(ep,last['step']) else None,front_shots=own_fires,partner_shots=ally_fires,partner_same_target_shots=ally_targeted,legal_partner_at_start=legal(sub[0],b,e),partner_ever_legal=any(b in r['allies'] and e in r['visible_enemies'] and legal(r,b,e) for r in sub),real_distance=dist(sub[0]['allies'][a][1],sub[1]['allies'][a][1]) if len(sub)>1 and a in sub[1]['allies'] else None)

def one(s,arm):
 r=compare(s,arm,NONGIANT,True);rs=[]
 for c in r['cases']:
    if 'step' not in c:continue
    be,br=archived(s[5:],c['i'],'expanded',True) if s.startswith('arch_') else fetch(s,NONGIANT,c['i'],True);ce,cr=fetch(s,arm,c['i'],True);j=c['step']-1;k=min(j+4,len(cr)-1,len(br)-1);m=cr[j]['tactic']
    if not isinstance(m,dict) or 'pursuer' not in m:continue
    a,e,b=m['actor'],m['pursuer'],m['partner'];rs.append(dict(split=s,scene=c['i'],seed=c['seed'],original=be['outcome'],candidate=ce['outcome'],step=j+1,front=a,partner=b,target=e,width=k-j,old=window(be,br,j,k,a,e,b),new=window(ce,cr,j,k,a,e,b)))
 return rs
if __name__=='__main__':
 for arm in sys.argv[1:] or ['relay_hold','relay_delay','relay_pulse']:
    rr=sum((one(s,arm) for s in ['arch_D','arch_V','arch_X','arch_Y']),[]);stats={}
    for field in ['front_alive','team_hp','front_hp','front_shots','partner_shots','partner_same_target_shots','partner_ever_legal']:
        stats[field]=[round(sum(r[branch][field] for r in rr),2) for branch in ('old','new')]
    seen=[r for r in rr if r['old']['foe_hp'] is not None and r['new']['foe_hp'] is not None];stats['fully_visible_enemy_windows']=len(seen);stats['net_hp_delta']=sum(r['new']['team_hp']-r['old']['team_hp']-(r['new']['foe_hp']-r['old']['foe_hp']) for r in seen);(HERE/'reports'/f'{arm}_role_returns.json').write_text(json.dumps(dict(n=len(rr),stats=stats,pairs=rr),indent=1)+'\n');print(arm,len(rr),stats)
