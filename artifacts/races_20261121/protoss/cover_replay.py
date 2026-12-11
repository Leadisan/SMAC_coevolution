"""Verify the true first unit-count deficit from replay events; decision makers never see tracker data."""
import gzip,json,collections,math
import mpyq
from s2protocol import versions
from assess import HERE,game
from experiment import native
from handoff_features import accept
DEC=versions.build(75689);TYPES={'Zealot','Colossus','Stalker'}

def timeline(s,a,i):
    ep,trace=game(s,a,i,True);p=ep['replay'];arc=mpyq.MPQArchive(p);born={};events=[];cancelled=set()
    for z in DEC.decode_replay_tracker_events(arc.read_file('replay.tracker.events')):
        k=(z.get('m_unitTagIndex'),z.get('m_unitTagRecycle'));t=z['_event'];name=z.get('m_unitTypeName',b'').decode()
        if t.endswith('UnitBornEvent') and name in TYPES:born[k]=(z['m_controlPlayerId'],name)
        if t.endswith('UnitDiedEvent') and k in born:
            assert k not in cancelled;cancelled.add(k);owner,kind=born[k];loop=z['_gameloop'];events.append(dict(owner=owner,kind=kind,loop=loop,step=max(1,math.ceil((loop-2)/8))))
    assert collections.Counter(o for o,k in born.values())=={1:5,2:5}
    live={1:5,2:5};first=None
    for loop in sorted({ev['loop'] for ev in events}):
        for ev in events:
            if ev['loop']==loop:live[ev['owner']]-=1
        if live[1]<live[2]:first=next(ev['step'] for ev in events if ev['loop']==loop);break
    return ep,trace,events,first

def report():
    data=native.read(HERE/'cover_model.json');model=data['selection']['rule'];out={}
    for s,rs in data['rows'].items():
        rec=[]
        for r in rs:
            if not r['features'] or not accept(model,r['features']):continue
            i=r['scene'];step=r['features']['step'];b,bt,be,bd=timeline(s,'four_unit',i);c,ct,ce,cd=timeline(s,'tether',i)
            assert all(x['before']==y['before'] and x['actions']==y['actions'] for x,y in zip(bt[:step-1],ct[:step-1]));assert bt[step-1]['before']==ct[step-1]['before']
            j=next(j for j in range(5) if bt[step-1]['actions'][j]!=ct[step-1]['actions'][j]);u=bt[step-1]['allies']['u'+str(j)];local={}
            for a in ['one_tether','omit_tether']:
                sal=game(s,a,i,True)
                if not sal:continue
                ep,sub=sal;assert all(x['before']==y['before'] for x,y in zip(bt[:step],sub[:step]));local[a]=ep['outcome']
            rec.append(dict(scene=i,seed=b['sc2_seed'],step=step,first_deficit_original=bd,first_deficit_candidate=cd,decision_preceded_first_deficit=bd is None or step<=bd,actor='u'+str(j),actor_type=u[0],actor_hp=u[2]+u[3],actor_cooldown=u[4],old=bt[step-1]['actions'][j],new=ct[step-1]['actions'][j],opportunity=r['features'],base=b['outcome'],tether=c['outcome'],first_death_old=be[0] if be else None,first_death_new=ce[0] if ce else None,**local))
        out[s]=rec
    (HERE/'reports'/'cover_before_deficit.json').write_text(json.dumps(out,ensure_ascii=False,indent=1)+'\n')
    for s,rows in out.items():
        print(s, len(rows),sum(r['decision_preceded_first_deficit'] for r in rows));
        for r in rows:
            if (r['base']=='win')!=(r['tether']=='win'):
                print(r['scene'],r['step'],r['first_deficit_original'],r['actor'],r['base'],r['tether'],r.get('one_tether'),r.get('omit_tether'))
if __name__=='__main__':report()
