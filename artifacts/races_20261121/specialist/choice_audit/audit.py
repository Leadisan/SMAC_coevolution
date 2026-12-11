"""Independent read-only trajectory audit, limited to D/V/X. Does not launch the game."""
from collections import Counter
from functools import lru_cache
from itertools import combinations
from math import dist,comb
from pathlib import Path
import gzip,hashlib,json,sys
DEST=Path(__file__).resolve().parent
S=DEST.parent
P=S.parent/'protoss'
def read(path):return json.loads(path.read_bytes())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def manifest(st):
    assert st in ('D','V','X')
    return read(S/'manifests'/(st+'.json'))['episodes']
def available(root,st,arm,i):return (root/'games'/st/arm/f'{i:03d}'/'completion.json').exists()
@lru_cache(maxsize=48)
def game(root,st,arm,i):
    assert st in ('D','V','X')
    p=root/'games'/st/arm/f'{i:03d}';mfile=p/'completion.json';receipt=read(mfile);d=p/str(receipt['attempt'])
    result=read(d/'result.json');r=result['episode']
    assert receipt['sha']==sha(d/'result.json') and read(d/'exit.json')['code']==0
    assert result['arm_sha']==sha(root/'arms'/(arm+'.json')) and result['manifest_sha']==sha(root/'manifests'/(st+'.json'))
    assert result['trace_sha']==sha(d/'trace.jsonl.gz') and r['replay_sha256']==sha(d/'episode.SC2Replay')
    meta=manifest(st)[i-1];assert r['scenario_sha256']==meta['sha256'] and r['sc2_seed']==meta['sc2_seed'] and r['complete']
    with gzip.open(d/'trace.jsonl.gz','rt') as stream:t=[json.loads(a) for a in stream]
    assert len(t)==r['steps'] and all(all(m[a] for m,a in zip(row['masks'],row['actions'])) for row in t)
    return r,t
def releases(rows,j,a):
    c=[];opps=[];thresholds=[]
    for row in rows[j:j+5]:
        u=row['allies'].get(a)
        if not u:break
        c.append(u[4]);opps.append(row['actions'][int(a[1:])])
    flags=[after>max(0,before-8)+.5 for before,after in zip(c,c[1:])]
    return dict(cooldown=c,available_transitions=len(flags),shoot_flags=flags,actions=opps,shots=sum(flags),first_shot=int(flags[0]) if flags else None)
def local(r,row,a):
    profiles={v['unit_type_id']:v for v in r['balance_audit']['profiles'].values()}
    u=row['allies'][a];my=profiles[u[0]];own_rad=my['shared_attributes']['radius'];gun=max(w['range'] for w in my['weapons'])
    near=[];al=row['masks'][int(a[1:])]
    for e,v in row['visible_enemies'].items():
        g=dist(u[1],v[1]);radius=own_rad+profiles[v[0]]['shared_attributes']['radius']
        if g<=gun+radius+.002:near.append([e,round(g,3),bool(al[6+int(e[1:])])])
    return near
def diff(r,t,r2,t2):
    assert r['initial_state_sha256']==r2['initial_state_sha256'] and r['scenario_sha256']==r2['scenario_sha256']
    for j,(x,y) in enumerate(zip(t,t2)):
        assert all(x[k]==y[k] for k in ('step','allies','visible_enemies','masks','before'))
        ids=['u'+str(k) for k,(a,b) in enumerate(zip(x['actions'],y['actions'])) if a!=b]
        if ids:return j,ids
    assert len(t)==len(t2) and r['outcome']==r2['outcome']
    return None,[]
def compare(st,i,base,arm,root=S,base_root=S,strict=True):
    r,t=game(base_root,st,base,i);v,z=game(root,st,arm,i);j,ids=diff(r,t,v,z)
    data=dict(scene=i,seed=r['sc2_seed'],colossus=any(u[0]==4 for u in t[0]['allies'].values()),before=r['outcome'],after=v['outcome'],base=base,variant=arm,first_step=t[j]['step'] if j is not None else None,actors=[])
    if j is None:return data
    for a in ids:
        k=int(a[1:]);old,new=t[j]['actions'][k],z[j]['actions'][k];unit=t[j]['allies'][a];op=local(r,t[j],a)
        if strict:assert unit[0]==74 and old in (2,3,4,5) and new==1 and unit[4]<=8 and op,(st,i,j,a,old,new,op)
        if unit[0]==74 and old in (2,3,4,5) and new==1:
            data['actors'].append(dict(actor=a,from_action=old,to_action=new,cd=unit[4],native_options=op,control=releases(t,j,a),branch=releases(z,j,a)))
    data['single_changed_actor']=len(ids)==1;data['all_changed_actors']=ids
    return data
def all_orders(st,arm,i):
    r,t=game(S,st,arm,i);seen=set();records=[]
    for j,row in enumerate(t):
        if not row['visible_enemies']:continue
        src=row['tactic'].get('base')
        if src is None:continue
        for k,(old,new) in enumerate(zip(src,row['actions'])):
            if old==new:continue
            a='u'+str(k);u=row['allies'][a]
            assert a not in seen and u[0]==74 and old in (2,3,4,5) and new==1 and u[4]<=8 and local(r,row,a)
            seen.add(a);records.append(dict(actor=a,step=row['step'],from_action=old,release=releases(t,j,a)))
    if arm=='first_choice':assert len(records)<=1
    return dict(scene=i,orders=records)
def count(rows):
    x=Counter();x['n']=len(rows);x['base_wins']=sum(r['before']=='win' for r in rows);x['new_wins']=sum(r['after']=='win' for r in rows)
    for r in rows:
        old=r['before']=='win';new=r['after']=='win';x['rescued']+=new and not old;x['dropped']+=old and not new
        if r['first_step'] is None:continue
        x['different_games']+=1;x['single_first_actor_games']+=r.get('single_changed_actor',False)
        for u in r['actors']:
            a,b=u['control'],u['branch'];x['actors_at_first_divergence']+=1
            x['actors_with_a_legal_attack']+=any(z[2] for z in u['native_options'])
            n=min(a['available_transitions'],b['available_transitions'])
            x['common_actor_steps']+=n;x['complete_four_actor_windows']+=n==4
            if n:
                x['observed_next_actor_pairs']+=1;x['next_old_shots']+=a['first_shot'];x['next_new_shots']+=b['first_shot']
            x['common_window_old_shots']+=sum(a['shoot_flags'][:n]);x['common_window_new_shots']+=sum(b['shoot_flags'][:n])
            if n==4:
                x['full_four_old_shots']+=a['shots'];x['full_four_new_shots']+=b['shots']
    w=x['rescued'];l=x['dropped'];x['exact_p']=min(1,2*sum(comb(w+l,k) for k in range(0,min(w,l)+1))/2**(w+l))
    return dict(x)
def grouped(rows):
    return {'all':count(rows),'with_colossus':count([x for x in rows if x['colossus']]),'no_colossus':count([x for x in rows if not x['colossus']])}
def verify_proxy(st):
    # Execute the real frozen blend method on every archived step while injecting
    # the actual native archived child action. No SC2 process or hidden field.
    sys.path.insert(0,str(S))
    import blend
    class Archived:
        def __init__(self):self.actions=None
        def act(self,payload,base):return self.actions
    eps=manifest(st);episodes=steps=0
    for i,ep in enumerate(eps,1):
        if 'colossus' in ep['episode_config']['team_gen']['ally_team'] or not available(S,st,'archive',i):continue
        r,ts=game(S,st,'archive',i);stub=Archived()
        m=object.__new__(blend.TeamPolicy);m.variant='blend';m.arch=stub;m.original=None;m.comp=None;m.last={}
        for row in ts:
            assert not any(u[0]==4 for u in row['allies'].values())
            living={a:{'alive':True,'unit_type_id':v[0],'position':v[1]} for a,v in row['allies'].items()}
            visible={e:{'position':v[1]} for e,v in row['visible_enemies'].items()}
            stub.actions=row['actions']
            out=m.act({'state':{'allies':living,'visible_enemies':visible}},row['p0'])
            assert out is stub.actions and not m.telemetry['changed']
            steps+=1
        episodes+=1
    return dict(episodes=episodes,recorded_steps=steps,change_count=0,script='blend.TeamPolicy.act plus actual stance.choose over recorded archive child outputs',hashes={k:sha(S/k) for k in ['blend.py','stance.py','archive_tree.py','choice_model.py','choice_model.json']})
def build(require_full):
    data={'groups':{},'paired':{},'all_observed_interventions':{},'proxy':{},'manifest_counts':{}}
    for st in ['V','X']:
        eps=manifest(st);groups=[v['episode_config']['team_gen']['ally_team'] for v in eps]
        ids=[i for i,g in enumerate(groups,1) if 'stalker' in g and (st!='X' or 'colossus' not in g)]
        data['manifest_counts'][st]=dict(total=len(eps),eligible=len(ids),no_colossus=sum('colossus' not in g for g in groups),no_stalker=sum('stalker' not in g for g in groups))
        for arm in (('first_choice','each_choice','each_vs_first') if st=='V' else ('each_choice',)):
            chosen='each_choice' if arm=='each_vs_first' else arm
            rows=[];opps=[]
            for i in ids:
                g=groups[i-1];b='first_choice' if arm=='each_vs_first' else ('blend' if 'colossus' in g else 'archive')
                ready=all(available(S,st,a,i) for a in (b,chosen))
                if not ready:
                    if require_full:raise RuntimeError(f'Await {st}/{b},{chosen}/{i}')
                    continue
                rows.append(compare(st,i,b,chosen))
                if arm!='each_vs_first':opps.append(all_orders(st,chosen,i))
            name=st+'_'+arm;data['paired'][name]=rows;data['groups'][name]=grouped(rows);data['all_observed_interventions'][name]=opps
    for st in ['V','X']:
        vals=[];g=manifest(st)
        for i,v in enumerate(g,1):
            units=v['episode_config']['team_gen']['ally_team']
            if 'colossus' in units or 'stalker' not in units or not available(S,st,'archive',i):continue
            vals.append(compare(st,i,'four_unit','archive',S,P,False))
        data['proxy'][st+'_four_unit_vs_archive_no_colossus']=dict(stats=count(vals),nonidentical_scenes=[r['scene'] for r in vals if r['first_step'] is not None])
    data['proxy']['full_blend_reexecution']={st:verify_proxy(st) for st in ['V','X']}
    return data
if __name__=='__main__':
    require_full='--partial' not in sys.argv
    v=build(require_full)
    file=DEST/('trajectory_results.json' if require_full else 'partial.json')
    file.write_text(json.dumps(v,indent=2))
    for k,d in v['groups'].items():print(k,d['all'])
    print('proxy',v['proxy']['full_blend_reexecution'])
