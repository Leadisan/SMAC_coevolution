"""Recompute every win and interaction from the sealed split, plus paired bootstrap."""
import csv
import numpy as np
from common import *
from verify import seal
from collections import Counter
import math
def ci(x,nboot=10000):
    x=np.asarray(x,dtype=float)
    m,n=x.shape
    g=np.random.default_rng(934011)
    bins=[]
    # Independent resampling of training teams and test configurations.
    for i in range(0,nboot,100):
        idx=g.integers(m,size=(100,m))
        weights=np.eye(m)[idx].mean(axis=1)
        take=g.integers(n,size=(100,n))
        bins.extend(np.take_along_axis(weights@x,take,axis=1).mean(axis=1))
    return (100*np.percentile(bins,[2.5,97.5])).round(3).tolist()
def contrast(x,y):
    v=x.astype(int)-y.astype(int)
    return dict(net=int(v.sum()),saved=int((v==1).sum()),lost=int((v==-1).sum()),
        positive=int((v.sum(1)>0).sum()),tied=int((v.sum(1)==0).sum()),negative=int((v.sum(1)<0).sum()),
        delta_pp=round(float(v.mean()*100),3),ci95=ci(v))
def interactions(v):
    return dict(delta_pp=round(float(v.mean()*100),3),ci95=ci(v),by_team=v.sum(1).tolist())
def write(p,r):
    with open(p,'w',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=list(r[0]))
        w.writeheader()
        w.writerows(r)

def results():
    seal()
    lock=sha(OUT/'sealed.json')
    terms={}
    rows=[]
    counts=Counter()
    best=[]
    for s in SEEDS:
        d=seedpath(s)
        rdir=OUT/'panels'/str(s)
        report=load(rdir/'report.json')
        assert report['lock']==lock and report['seed']==s
        bank={}
        for k,m in report['traces'].items():
            p=rdir/m['file']
            if p not in bank:
                assert sha(p)==m['sha']
                with np.load(p) as z:
                    a=z['actions']
                    e=z['events']
                assert a.shape==(10,4096,3) and e.shape==(4096,9)
                assert np.array_equal((a[:,:,0]==15).any(0),e[:,3]<=10)
                bank[p]=e
            terms.setdefault(k,[]).append(bank[p])
            assert int((bank[p][:,3]<=10).sum())==m['wins']
        counts['unique_game_rollouts']+=len(bank)*4096
        row={'seed':s}
        for arm in ('joint','precommit','feedback'):
            c=load(d/('r1.json' if arm=='joint' else arm+'_choice.json'))
            for field in ('focus','reward','plan'):
                if field in c:row[arm+'_'+field]=c[field]
            row[arm+'_deploy']=load(d/(arm+'.json'))['chosen']
        for k in ['focus','plan','reward','deploy']:
            counts[k+'_changed']+=int(row['feedback_'+k]!=row['precommit_'+k])
        counts['feedback_changed_joint_plan']+=int(row['feedback_plan']!=row['joint_plan'])
        for k,m in report['traces'].items():row[k]=m['wins']
        row['net']=row['feedback']-row['precommit']
        gains={r:row['alt_'+r] for r in ROLES}
        for arm in ['feedback','precommit']:
            counts[arm+'_hit_best']+=int(gains[row[arm+'_focus']]==max(gains.values()))
        rows.append(row)
    mats={k:np.stack(e) for k,e in terms.items()}
    y={k:(v[:,:,3]<=10).astype(int) for k,v in mats.items()}
    comps={}
    for left,right in [('feedback','precommit'),('feedback','uniform'),('feedback','joint'),('joint','base'),
                       ('role_only','precommit'),('feedback','role_only'),('feedback_direct','precommit_direct'),
                       ('feedback','feedback_parent'),('precommit','precommit_parent'),
                       ('joint_route_feedback','joint_route_precommit'),('joint_route_feedback','joint_route_joint'),
                       ('feedback','feedback_joint_tactic'),('joint_route_joint','base_route_joint')]:
        comps[left+'__'+right]=contrast(y[left],y[right])
    w=y['feedback']-y['feedback_parent']-y['feedback_old_peers']+y['joint_old_peers']
    u=y['joint_route_feedback']-y['joint_route_precommit']-y['base_route_feedback']+y['base_route_precommit']
    reach={}
    for k,e in mats.items():
        ready=e[:,:,[0,4,5]].max(2)<=9
        reach[k]=dict(wins=int(y[k].sum()),success_pct=round(float(y[k].mean()*100),3),
                      early_ready=int(ready.sum()),both_supplied_by_9=int((e[:,:,[4,5]].max(2)<=9).sum()),
                      events_by_10=(e<=10).sum((0,1)).tolist())
    # Keep all joint opportunities including failures; no cut on observed win.
    def opp(k):return mats[k][:,:,[4,5]].max(2)<=9
    gain=contrast(opp('joint_route_joint'),opp('base_route_joint'))
    n=16*4096
    save_json(OUT/'scores.json',dict(n=n,lock=lock,counts=dict(counts),outcomes=reach,contrasts=comps,
                paired_sword_input_gain=gain,interaction_specialist_peers=interactions(w),interaction_schedule=interactions(u)))
    write(OUT/'teams.csv',rows)
    test=np.load(OUT/'test.npy')
    with open(OUT/'paired.csv','w',encoding='utf-8-sig') as f:
        writer=csv.writer(f)
        labels=['base','joint','feedback','precommit','uniform','role_only']
        writer.writerow(['training_seed','case_index','world_key','batch_row','layout']+labels)
        for i,s in enumerate(SEEDS):
            for b in range(4096):
                writer.writerow([s,b,92000000+b//1024,b%1024,' '.join(map(str,test[b].reshape(-1)))]+[y[l][i,b] for l in labels])
    print('primary',comps['feedback__precommit'], 'roles',comps['role_only__precommit'],counts)
if __name__=='__main__':results()
