"""Summarize first friendly casualties from public native Terran traces."""
from collections import Counter,defaultdict
from functools import lru_cache
import gzip,hashlib,json,math,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
ART=HERE.parents[1]
NIGHT=ART/'dual_track_20261122/terran'
CYCLE=ART/'cycle_20261122/terran'
sys.dont_write_bytecode=True
sys.path.insert(0,str(NIGHT))
from features import proposed_relay
def read(p):return json.loads(p.read_bytes())
def dump(name,d): (HERE/name).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def frames(p):
    with gzip.open(p,'rt') as f:return json.load(f)
def idx(s):return int(s[1:])
def tid(s):return 'e'+str(s-6) if s>=6 else None
def direct(f,a,e):return bool(f['masks'][idx(a)][6+idx(e)])
def ground(f):return {a:u for a,u in f['allies'].items() if u[0]!=54}
def threats(f):return {a:u for a,u in f['enemies'].items() if u[0]!=54}
def reach(u,v):
    if u[0]==54 or (u[0]==51 and v[0]==54):return False
    radius={48:.375,51:.5625,54:.75}
    return math.dist(u[1],v[1])<=(5 if u[0]==48 else 6)+radius[u[0]]+radius[v[0]]
def supports(f,actor):
    victim=f['allies'][actor];guns=ground(f);foes=threats(f)
    menace={e:v for e,v in foes.items() if reach(v,victim)}
    allies=[a for a,u in guns.items() if a!=actor and u[3]<=8 and any(reach(u,v) and direct(f,a,e) for e,v in menace.items())]
    geom=[a for a,u in guns.items() if a!=actor and u[3]<=8 and any(reach(u,v) for v in menace.values())]
    inrange=[a for a,u in guns.items() if a!=actor and any(reach(u,v) for v in menace.values())]
    currently=[a for a in allies if tid(f['actions'][idx(a)]) in menace]
    attacks=[a for a,u in guns.items() if any(direct(f,a,e) for e in foes)]
    common=max((sum(u[3]<=8 and reach(u,v) and direct(f,a,e) for a,u in guns.items()) for e,v in foes.items()),default=0)
    healers=[m for m,u in f['allies'].items() if u[0]==54 and m!=actor and direct(f,m,actor)]
    beam=[m for m in healers if f['actions'][idx(m)]==6+idx(actor)]
    return dict(menace=sorted(menace),helpers=allies,geometry_helpers=geom,inrange_helpers=inrange,
                helpers_targeting_threat=currently,any_legal_ground=bool(attacks),max_same_ready=common,medics_legal=healers,medics_ordered=beam,
                category='no_legal_ground' if not attacks else ('no_ready_pair' if common<2 else 'ready_pair'))
def firstloss(tr):
    for i,(f,g) in enumerate(zip(tr,tr[1:])):
        gone=sorted(f['allies'].keys()-g['allies'].keys())
        if gone:return i,gone
    return None,[]
def observed_shots(tr,k,lo,actors=None):
    shots=0
    for i in range(lo,k):
        f,g=tr[i:i+2]
        for a,u in ground(f).items():
            if a not in g['allies'] or (actors is not None and a not in actors):continue
            shots+=g['allies'][a][3]>max(0,u[3]-8)+.5
    return shots
def row(folder,split,arm='join_line'):
    r=read(folder/'result.json')
    assert r['arm']==arm and r['errors']==0 and r['version']=='4.10.0.75689'
    assert digest(folder/'trace.json.gz')==r['trace_sha'] and digest(folder/'episode.SC2Replay')==r['replay_sha']
    return r,frames(folder/'trace.json.gz')
@lru_cache(maxsize=None)
def panel(path):return read(Path(path))
def study(root,split,folder,kind):
    r,tr=row(folder,split)
    ep=panel(str(root/'panels'/(split+'.json')))['episodes'][int(folder.name)-1]
    assert ep['sc2_seed']==r['seed'] and ep['sha256']==r['scenario']
    h=dict(group=kind,seed=r['seed'],initial=r['initial'],scenario=r['scenario'],file=str(folder.relative_to(ART)),
           split=split,outcome=r['outcome'],steps=len(tr),roster=sorted(u[0] for u in tr[0]['allies'].values()),
           spread=max(math.dist(u[1],v[1]) for u in tr[0]['allies'].values() for v in tr[0]['allies'].values())>6,
           dead_enemies_final=r['info']['dead_enemies'])
    k,dead=firstloss(tr);h['pre_loss_step']=None if k is None else k+1
    if k is not None:
        a=dead[0];f=tr[k]
        ss=supports(f,a);vict=f['allies'][a];fp=tr[max(0,k-2)]['allies'][a]
        enemy_ground=threats(f);covers=[]
        for fr in tr[max(0,k-2):k+1]:
            v=supports(fr,a)
            covers.append(dict(threats=len(v['menace']),support=len(v['helpers']),geometry_support=len(v['geometry_helpers']),targets_threat=len(v['helpers_targeting_threat'])))
        ally_ground=ground(f); nearest=min((math.dist(vict[1],u[1]) for b,u in ally_ground.items() if b!=a),default=None)
        h.update(dead=dead,dead_kind=vict[0],dead_hp=vict[2],dead_cd=vict[3],dead_cmd=f['actions'][idx(a)],blood_two=round(fp[2]-vict[2],3),
                 cover=ss,cover_previous=covers,buddy_distance=nearest,team_shots_prev2=observed_shots(tr,k,max(0,k-2)),death_hp_delta_round=round(sum(u[2] for u in tr[k+1]['allies'].values())-sum(u[2] for u in f['allies'].values()),2),
                 all_foes_visible=len(f['enemies'])==5,visible_foes=len(f['enemies']))
    def phase(t):
        if t is None:return 'never'
        return 'before_or_at' if k is None or t<=k+1 else 'later'
    if kind=='current':
        for ar in ('target_tree','relay_guard','both_tracks'):
            rr,cand=row(folder.parent.parent/ar/folder.name,split,ar)
            assert rr['initial']==r['initial'] and rr['scenario']==r['scenario']
            offer=next((f['step'] for f in cand if 'tree_keep_' in f['mode'] or 'tree_accept_' in f['mode']),None)
            take=next((f['step'] for f in cand if 'tree_accept_' in f['mode']),None)
            relay=next((f['step'] for f in cand if f['mode'].startswith('relay_u')),None)
            ch=next((x['step'] for x,y in zip(tr,cand) if x['actions']!=y['actions']),None)
            h[ar]=dict(proposal=offer,accepted=take,relay=relay,first_change=ch,phase=phase(ch),outcome=rr['outcome'])
        broad=next((i+1 for i in range(1,len(tr)) if proposed_relay(tr[i],tr[i]['actions'],tr[i-1],False)),None)
        narrow=next((i+1 for i in range(1,len(tr)) if proposed_relay(tr[i],tr[i]['actions'],tr[i-1],True)),None)
        assert narrow==h['relay_guard']['first_change']
        h['broad_relay']=broad
    return h
def summarize(rows):
    r=[x for x in rows if x['pre_loss_step'] is not None]
    med=[x for x in r if 54 in x['roster'] and x['dead_kind']!=54]
    return dict(n=len(rows),observed_first_casualty=len(r),spread=sum(x['spread'] for x in rows),with_med=sum(54 in x['roster'] for x in rows),spread_med=sum(54 in x['roster'] and x['spread'] for x in rows),
      last_frame=Counter(x['cover']['category'] for x in r),victim=Counter(x['dead_kind'] for x in r),
      threatened_two=sum(len(x['cover']['menace'])>=2 for x in r),
      no_timed_support=sum(bool(x['cover']['menace']) and not x['cover']['helpers'] for x in r),
      no_natural_timed_support=sum(bool(x['cover']['menace']) and not x['cover']['geometry_helpers'] for x in r),
      exposed_unsupported=sum(len(x['cover']['menace'])>=2 and not x['cover']['helpers'] for x in r),
      exposed_no_natural_support=sum(len(x['cover']['menace'])>=2 and not x['cover']['geometry_helpers'] for x in r),
      two_frames_exposed_unsupported=sum(sum(c['threats']>=2 and c['support']==0 for c in x['cover_previous'])>=2 for x in r),
      legal_med=sum(bool(x['cover']['medics_legal']) for x in med),ground_first_death_with_med=len(med),
      ordered_med=sum(bool(x['cover']['medics_ordered']) for x in med),
      with_med_unsupported_threatened=sum(len(x['cover']['menace'])>=2 and not x['cover']['helpers'] for x in med),
      direct_shot_prev2=sum(x['team_shots_prev2']>0 for x in r),
      firstloss_before_10=sum(x['pre_loss_step']<=10 for x in r),no_enemy_killed=sum(x['dead_enemies_final']==0 for x in rows))
def coverage(rows):
    out={}
    for arm in ('target_tree','relay_guard','both_tracks'):
        recs=Counter()
        for h in rows:
            c=h[arm];k=h['pre_loss_step']
            if arm=='target_tree':
                if c['proposal'] is None:label='no_proposal'
                elif c['accepted'] is None:label='rejected_after_loss' if k and c['proposal']>k else 'rejected_before_or_no_loss'
                else:label='changed_after_loss' if k and c['first_change']>k else 'changed_before_or_no_loss'
            else:label=c['phase']
            recs[label]+=1
        out[arm]=recs
    out['broad_relay_count']=sum(x['broad_relay'] is not None for x in rows)
    return out
def main():
    configs=[(NIGHT,['Confirm1','Confirm2','Confirm3'],'current'),(CYCLE,['B1','B2','B3'],'older_formal'),(NIGHT,['Test1','Test2','Test3'],'pilot'),(NIGHT/'second',['Fresh1','Fresh2','Fresh3'],'second_pilot'),(NIGHT,['Dev'],'development'),(CYCLE,['R2','R3','R4','R5'],'development')]
    rows=[];ids={};layouts={};duplicates=[];oldlock=read(CYCLE/'locks/join_line.json')
    for root,ss,kind in configs:
        for s in ss:
            assert panel(str(root/'panels'/(s+'.json')))['env_args']==panel(str(NIGHT/'panels/Confirm1.json'))['env_args']
            for d in sorted((root/'games'/s/'join_line').glob('*')):
                if not (d/'result.json').exists():continue
                rec=read(d/'result.json')
                assert not (set(oldlock.items())-set(rec['source'].items()))
                if rec['seed'] in ids:
                    assert ids[rec['seed']]==rec['initial'];continue
                ids[rec['seed']]=rec['initial']
                if rec['initial'] in layouts:
                    duplicates.append([str(d.relative_to(ART)),layouts[rec['initial']]]);continue
                layouts[rec['initial']]=str(d.relative_to(ART));rows.append(study(root,s,d,kind))
    assert len(set(x['initial'] for x in rows))==len(rows)
    dump('episodes.json',rows);dump('duplicate_initials.json',duplicates)
    out={}
    for g in ('current','older_formal','pilot','second_pilot','development'):
        out[g]={}
        for x in ('win','loss','draw','timeout'):
            data=[r for r in rows if r['group']==g and r['outcome']==x]
            if data:
                out[g][x]=summarize(data)
                if g=='current':out[g][x]['coverage']=coverage(data)
    dump('summary.json',out)
    print(json.dumps({k:{a:b['n'] for a,b in o.items()} for k,o in out.items()}))
    print(json.dumps(out['current'],ensure_ascii=False))
if __name__=='__main__':main()
