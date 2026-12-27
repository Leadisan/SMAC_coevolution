"""Exploratory analysis after audit. Keep selection evidence separate from paired independent outcomes."""
import csv
from collections import defaultdict,Counter
from audit import SEEDS,OUT,RUN,MAIN,load,sha,boot
import numpy as np

def diff(a,x,y):
    v=np.array([[int(i[x]['won'])-int(i[y]['won']) for i in a[s].values()] for s in SEEDS])
    return dict(n=v.size,net=int(v.sum()),saved=int((v>0).sum()),lost=int((v<0).sum()),
        positive=int((v.sum(1)>0).sum()),pp=round(100*v.mean(),3),ci=boot(v))

def analyze():
    checked=load(OUT/'rechecked.json')
    assert all(sha(RUN/k)==h for k,h in checked['hashes'].items())
    a=defaultdict(lambda:defaultdict(dict))
    with (RUN/'paired.csv').open() as f:
        for row in csv.DictReader(f):
            if row['panel']!=MAIN:continue
            a[row['seed']][row['case']][row['arm']]=row
    assert len(a)==8 and all(len(v)==512 for v in a.values())
    out={}
    for x,y in [('full','base'),('r1','base'),('full','precommit'),('full','r1'),('precommit','r1'),('r2','r1'),('full','r2'),
                ('full','replay'),('full','keep_M'),('keep_M','r1'),('full','keep_MF'),('full','keep_MR'),('full','keep_FR')]:
        out[x+'__'+y]=diff(a,x,y)
    assert out['full__r1']['net']==out['full__keep_M']['net']+out['keep_M__r1']['net']
    strata=defaultdict(Counter)
    byseed={}
    panels=load(RUN/'results.json')['panels'][MAIN]
    examples={}
    for s in SEEDS:
        d=RUN/'seeds'/('s'+s)/'decisions'
        h=load(d/'full_final.json')['history']
        pre=load(d/'precommit.json')
        history=[]
        for r,row in enumerate(h,1):
            k=row['skill']
            arm=load(d/f'full_r{r}_job.json')['training']
            rec=load(RUN/'jobs'/arm['tag']/'result.json')
            task=arm['lib'][k]['task']
            q=next(t for t in pre if t['skill']==k)
            history.append(dict(skill=k,previous=row['previous'],current=row['plan'],unit=row['unit'],active=row['active'],
                first_loss_probe=row['replan']['next_gap'],actual_demand=task['feedback'],actual_handoff=task['handoff'],
                changed={x:[q[x],v] for x,v in task.items() if x not in ('name','gap','feedback','handoff','falsifier') and v!=q[x]},
                partner_steps={k:v for k,v in rec['stats'].items() if k.startswith('retained_') or k in ('active','after_M','parallel')},
                prior_reassigned=[c for c,v in row['plan'].items() if v.replace(k,'')!=row['previous'][c]]))
        values=panels['scores'][s]
        exp=Counter()
        for cid,r in a[s].items():
            t=r['full']
            f=int(t['won'])
            old=int(r['r1']['won'])
            pre_win=int(r['precommit']['won'])
            base=int(r['base']['won'])
            b=int(r['keep_M']['won'])
            m_before='M' in h[0]['plan'][t['cell']]
            m_now='M' in h[-1]['plan'][t['cell']]
            assert m_before==bool(int(r['r1']['M'])) and m_now==bool(int(t['M']))
            for group in [t['cell'],t['cell'].split('_')[0],t['roster'],'all']:
                strata[group].update(n=1,base=base,r1=old,full=f,precommit=pre_win,vs_pc=f-pre_win,vs_r1=f-old,
                    roster_shift=b-old,combat_increment=f-b,active_F=int(int(t['F'])>0),active_R=int(int(t['R'])>0),
                    changed_M=int(m_now!=m_before),parallel=int(int(t['parallel_FR'])>0))
            exp.update(changed_M=int(m_now!=m_before),combat_after_M=int(m_now and int(t['F'])+int(t['R'])>0),
                       parallel_FR=int(int(t['parallel_FR'])>0))
            if f!=old:
                lab=('save' if f else 'loss')
                condition='parallel' if int(t['parallel_FR']) else 'handover' if m_now and int(t['F'])+int(t['R']) else 'single'
                if lab+'_'+condition not in examples:
                    examples[lab+'_'+condition]=dict(seed=s,case=cid,roster=t['roster'],cell=t['cell'],
                        outcomes={k:int(v['won']) for k,v in r.items()},jobs={k:v['job'] for k,v in r.items()})
        byseed[s]=dict(history=history,coverage=exp,vs_base=values['full']-values['base'],vs_pc=values['full']-values['precommit'],
                       vs_r1=values['full']-values['r1'],vs_replay=values['full']-values['replay'])
    changes=Counter()
    for s,v in byseed.items():
        for i,h in enumerate(v['history'][1:],2):
            changes.update({f'round{i}_reassigned':int(bool(h['prior_reassigned'])),f'round{i}_changed_nonreward':int(any(k!='reward' for k in h['changed']))})
    report=dict(paired=out,domains=strata,byseed=byseed,first_examples_by_direction=examples,changes=changes)
    import json
    (OUT/'loop_evidence.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print('verified:',strata['all'],changes)
    print('vs_r1',out['full__r1'],'vs_pc',out['full__precommit'])
if __name__=='__main__':analyze()
