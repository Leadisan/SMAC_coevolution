"""Verify paired trajectories, eligibility, one-unit changes, local effects and whole-game effects."""
from collections import Counter
import gzip
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
FRESH=HERE.parent
ROOT=HERE.parents[3]
sys.path.insert(0,str(ROOT/'artifacts/dual_track_20261122/terran'))
from features import in_range

def read(p):
    with (gzip.open(p,'rt') if p.suffix=='.gz' else p.open()) as f:
        return json.load(f)

def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def load(root,stage,arm,i):
    folder=root/'games'/stage/arm/f'{i:03}'
    r=read(folder/'result.json')
    assert r['arm']==arm and r['errors']==0 and r['version']=='4.10.0.75689'
    assert r['source']==read(root/'locks'/f'{arm}.json')
    assert r['trace_sha']==digest(folder/'trace.json.gz') and r['replay_sha']==digest(folder/'episode.SC2Replay')
    trace=read(folder/'trace.json.gz');truth=read(folder/'observed_after.json.gz')
    assert r['steps']==len(trace)==len(truth)-1
    return r,trace,truth,folder

def pressure(f):
    own={a:v for a,v in f['allies'].items() if v[0]!=54}
    foes={e:v for e,v in f['enemies'].items() if v[0]!=54}
    res=set()
    for a,u in own.items():
        threats=[e for e,v in foes.items() if in_range(v,u)]
        if len(threats)>=2 and not any(b!=a and v[3]<=8 and any(in_range(v,foes[e]) and f['masks'][int(b[1:])][6+int(e[1:])] for e in threats) for b,v in own.items()):
            res.add(a)
    return res

def local(truth,k,actor):
    v=truth[k][1][actor[1:]]
    if v[1]<=0:return {'hp':0.,'alive':False,'threats':None}
    u=(v[0],v[2:])
    reachable=sum(in_range((w[0],w[2:]),u) for w in truth[k][2].values() if w[1]>0 and w[0]!=54)
    return {'hp':v[1],'alive':True,'threats':reachable}

def counts_on_truth(mark):
    return tuple(sum(v[0]!=54 and v[1]>0 for v in mark[j].values()) for j in (1,2))

def one(stage,i):
    r,tr,t,orig=load(FRESH,stage,'join_line',i)
    q,cu,u,dest=load(HERE,stage,'early_peel',i)
    assert all(r[k]==q[k] for k in ('initial','scenario','seed','version'))
    assert t[0]==u[0]
    opportunities=[];hidden_first=None;visible_first=None;prior=set()
    size=counts_on_truth(t[0]); assert size[0]==size[1]
    for j,row in enumerate(tr):
        warned=pressure(row); repeat=prior & warned;prior=warned
        if repeat and counts_on_truth(t[j])==size:
            if not opportunities:opportunities.append(j+1)
            if len([v for v in row['enemies'].values() if v[0]!=54])==size[1]:
                if visible_first is None:visible_first=(j+1,sorted(repeat)[0])
            elif hidden_first is None:hidden_first=j+1
    markers=[(j,json.loads(row['mode'].split('|early_support=')[1])) for j,row in enumerate(cu) if '|early_support=' in row['mode']]
    first=next((j for j,(a,b) in enumerate(zip(tr,cu)) if a['actions']!=b['actions']),None)
    assert len(markers)<=1
    if first is None:assert r['outcome']==q['outcome'] and t==u and len(tr)==len(cu)
    common=len(tr) if first is None else first+1
    for j in range(common):
        a=tr[j];b=cu[j].copy();b['mode']=b['mode'].split('|early_support=')[0]
        if j==first:
            who=[f'u{k}' for k,(x,y) in enumerate(zip(a['actions'],b['actions'])) if x!=y]
            assert len(who)==1 and markers[0][1]['actor']==who[0] and markers[0][1]['status']=='changed'
            assert all(b['masks'][idx][act] for idx,act in enumerate(b['actions']))
            b['actions']=a['actions']
        assert b==a and t[j]==u[j]
    if markers:
        j,meta=markers[0]
        assert visible_first==(j+1,meta['actor']),(stage,i,visible_first,(j+1,meta['actor']))
        assert len(markers)==1 and (j==first if meta['status']=='changed' else first is None)
    else:
        assert visible_first is None and first is None
        j=None;meta=None
    y={'stage':stage,'game':i,'seed':r['seed'],'baseline':r['outcome'],'candidate':q['outcome'],'status':meta['status'] if meta else 'no_trigger',
       'first_change':first+1 if first is not None else None,'trigger_step':j+1 if meta else None,'trigger':meta,
       'first_warning_when_both_full':opportunities[0] if opportunities else None,
       'first_unknown_enemy_count_while_intact':hidden_first,
       'baseline_trace':str((orig/'trace.json.gz').relative_to(ROOT)),
       'candidate_trace':str((dest/'trace.json.gz').relative_to(ROOT))}
    if j is not None:
        actor=meta['actor'];k=min(j+2,len(t)-1,len(u)-1)
        y.update(horizon_steps=k-j,entry=local(t,j,actor),post_original=local(t,k,actor),post_candidate=local(u,k,actor))
    return y

def summarize(rows):
    def score(key):return dict(Counter(r[key] for r in rows))
    gain=sum(r['candidate']=='win' and r['baseline']!='win' for r in rows)
    cost=sum(r['candidate']!='win' and r['baseline']=='win' for r in rows)
    m=gain+cost;p=1. if not m else min(1.,2*sum(math.comb(m,i) for i in range(min(gain,cost)+1))/2**m)
    changed=[r for r in rows if r['status']=='changed']
    same_threat=[r for r in changed if r['post_candidate']['alive'] and r['post_original']['alive']]
    return dict(n=len(rows),baseline=score('baseline'),candidate=score('candidate'),status=score('status'),gain=gain,cost=cost,
                net_pp=(gain-cost)*100/len(rows),p_exact=p,
                warning_before_ground_casualty=sum(r['first_warning_when_both_full'] is not None for r in rows),
                warning_entirely_unverified_due_to_visibility=sum(r['first_warning_when_both_full'] is not None and r['trigger'] is None for r in rows),
                first_warning_later_verified=sum(r['trigger'] is not None and r['first_warning_when_both_full']<r['trigger_step'] for r in rows),
                local_on_changed={'n':len(changed),'at_least_two_steps':sum(r['horizon_steps']==2 for r in changed),
                'mean_net_hp_loss_original':statistics.mean(r['entry']['hp']-r['post_original']['hp'] for r in changed) if changed else None,
                'mean_net_hp_loss_candidate':statistics.mean(r['entry']['hp']-r['post_candidate']['hp'] for r in changed) if changed else None,
                'alive_original':sum(r['post_original']['alive'] for r in changed),'alive_candidate':sum(r['post_candidate']['alive'] for r in changed),
                'alive_both':len(same_threat),
                'post_mean_threats_original':statistics.mean(r['post_original']['threats'] for r in same_threat) if same_threat else None,
                'post_mean_threats_candidate':statistics.mean(r['post_candidate']['threats'] for r in same_threat) if same_threat else None})

if __name__=='__main__':
    rows=[one(s,i) for s in ('S1','S2','S3') for i in range(151,201)]
    assert len({r['seed'] for r in rows})==150
    data={'all':summarize(rows),'by_block':{s:summarize([r for r in rows if r['stage']==s]) for s in ('S1','S2','S3')}}
    (HERE/'cases.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
    (HERE/'summary.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    print(data['all'])
