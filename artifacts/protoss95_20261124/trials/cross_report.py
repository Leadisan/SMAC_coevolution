"""Paired 2 x 2 scheduling/library feedback, stratified by the three natural game blocks."""
from collections import Counter
import json, random,sys
from pathlib import Path
from compare import HERE,native,audit
def summary(vals):
    return dict(increased=sum(z>0 for z in vals),decreased=sum(z<0 for z in vals),same=vals.count(0),net=sum(vals))
def ci_boot(rows,key):
    rng=random.Random(79615)
    groups={}
    for r in rows:groups.setdefault(r['group'],[]).append(r[key])
    estimates=[]
    for b in range(4000):
        x=sum(sum(rng.choices(q,k=len(q))) for q in groups.values())/len(rows)
        estimates.append(x)
    estimates.sort()
    return [estimates[int(.025*len(estimates))],estimates[int(.975*len(estimates))]]
def report(prefix,stages,label):
    a0='forward_model';a1='shot_history_safe';p0=prefix+'_k0';p1=prefix+'_k1'
    verified=[audit(stages,a0,a1),audit(stages,a0,p0),audit(stages,a1,p1)]
    rows=[]
    for low,old,new in zip(*(m['rows'] for m in verified)):
        assert (low['seed'],low['initial'])==(old['seed'],old['initial'])==(new['seed'],new['initial'])
        assert low['base']==old['base'] and low['new']==new['base']
        r=dict(group=low['split'],i=low['i'],seed=low['seed'],p0k0=int(low['base']=='win'),p0k1=int(low['new']=='win'),
               p1k0=int(old['new']=='win'),p1k1=int(new['new']=='win'),oldplan_first=old['first']['step'] if old['first'] else None,
               newplan_first=new['first']['step'] if new['first'] else None)
        r['lower_with_old_plan']=r['p0k1']-r['p0k0'];r['lower_with_new_plan']=r['p1k1']-r['p1k0']
        r['plan_with_old_library']=r['p1k0']-r['p0k0'];r['plan_with_new_library']=r['p1k1']-r['p0k1']
        r['interaction']=r['plan_with_new_library']-r['plan_with_old_library'];rows.append(r)
    arms=['p0k0','p0k1','p1k0','p1k1']
    totals={a:sum(r[a] for r in rows) for a in arms}
    contrasts={}
    for k in ('lower_with_old_plan','lower_with_new_plan','plan_with_old_library','plan_with_new_library','interaction'):
        v=[r[k] for r in rows];contrasts[k]=summary(v);contrasts[k]['paired_stratified_95_interval']=ci_boot(rows,k)
    out=dict(n=len(rows),outcome='whole-game win; draws count in denominator',arm_wins=totals,contrasts=contrasts,
             groups={g:{a:sum(r[a] for r in rows if r['group']==g) for a in arms} for g in stages},rows=rows)
    path=HERE/'reports'/(label+'_cross.json');path.write_text(json.dumps(out,indent=2))
    print(totals,contrasts)
if __name__=='__main__':report(sys.argv[1],sys.argv[2].split(','),sys.argv[3])
