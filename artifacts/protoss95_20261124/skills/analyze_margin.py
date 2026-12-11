"""Decompose the GLM contact-margin statistic in native four-beat outcome windows."""
import gzip,json,math
from pathlib import Path
import numpy as np
import contact_fit as proto
HERE=Path(__file__).resolve().parent
def features(s,z):
    standard=proto.native_features(s,z)
    if standard is None:return
    own,foe=z['allies'],z['visible_enemies']
    _,a,e=min((math.dist(u[1],v[1]),a,e) for a,u in own.items() if u[2]>0 for e,v in foe.items() if v[2]>0)
    eligible=[u for u in own.values() if u[2]>0 and u[0]==74 and proto.in_range(u,foe[e])]
    ready=sum(u[4]<=8 for u in eligible);recent=sum(u[4]>18 for u in eligible)
    threats=sum(proto.in_range(v,own[a]) for v in foe.values() if v[2]>0)
    delta=own[a][3]-s['allies'][a][3]
    return [*standard[:2],ready,recent,len(eligible)-ready-recent,threats,(delta>.05)-(delta<-.05)]
def coefficients(x,y,w):
    beta=np.zeros(x.shape[1]);penalty=np.eye(len(beta))*1.5;penalty[0,0]=.01;penalty[1,1]=.50
    for _ in range(24):
        p=1/(1+np.exp(-np.clip(x@beta,-35,35)));d=np.linalg.solve(x.T@((w*p*(1-p))[:,None]*x)+penalty,x.T@(w*(y-p))-penalty@beta)
        beta+=d
        if max(abs(d))<1e-6:break
    return beta
def main():
    rows=[];labels=[];weights=[];strata=[];stages=[]
    for root,splits in ((proto.ARCH,['learn','dev']),(proto.TRAIN,['train1','train2','train3'])):
        for s in splits:
            for f in sorted((root/s/'giant_cover_switch').glob('*/1/trace.jsonl.gz')):
                with gzip.open(f,'rt') as h:frames=list(map(json.loads,h))
                y=json.loads((f.parent/'result.json').read_text())['episode']['outcome']=='win'
                start=frames[0]['allies']
                dispersed=max(math.dist(v[1],u[1]) for v in start.values() for u in start.values())>9
                stalker=sum(u[0]==74 for u in start.values())
                windows=[x for k in range(0,len(frames)-4,4) if (x:=features(frames[k],frames[k+4]))]
                labels.extend([int(y)]*len(windows));rows.extend(windows);weights.extend([1/max(1,len(windows))]*len(windows));strata.extend([dispersed and stalker>=4]*len(windows));stages.extend([s]*len(windows))
    x,y,w,m,s=np.array(rows),np.array(labels),np.array(weights),np.array(strata),np.array(stages)
    report={}
    for label,condition in [('all',np.ones(len(y),bool)),('scattered4',m),('others',~m)]:
        report[label]={}
        for stage in ('combined','learn','dev','train1','train2','train3'):
            take=condition&(s!=stage)
            compact=np.stack([x[take,0],x[take,1],x[take,2]-x[take,5]+x[take,6]],axis=1);c=proto.fit(compact,y[take],w[take]);b=coefficients(x[take],y[take],w[take]);report[label][stage]=dict(n=int(sum(take)),simple_margin_hp=round(100*c[2]/c[1],3),logit_weights=[round(v,4) for v in b],hp_units=[round(100*v/b[1],2) for v in b[2:]] if b[1] else None)
    out={'feature_order':['constant','army_value_per100','ready_stalkers','recent_fire_stalkers','other_in_range_stalkers','threats','shield_delta_sign'],'regions':report}
    (HERE/'development/margin_decomposition.json').write_text(json.dumps(out,indent=2))
    print({k:v['combined'] for k,v in report.items()})
if __name__=='__main__':main()
