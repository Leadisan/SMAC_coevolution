"""Nested source-grouped selection of a shrinkage model for a single early support action."""
import json,gzip,sys,itertools
from pathlib import Path
from collections import Counter
import numpy as np
HERE=Path(__file__).resolve().parent;S=HERE.parent;H=S.parents[1];ROOT=H.parents[1]
sys.path.insert(0,str(S));import experiment as exp
from recovery import route,MAX_HP,hp,gap,ix,DIR,SPEED
def read(p):return json.loads(p.read_text())
ARMS=exp.ARMS[1:]
def vec(f,b,a):
    col=int(a.startswith('backup'));delay=int(a.endswith('wait'));idx=col if col<len(b['helpers']) else 0
    u=b['helpers'][idx];e=b['target'];subject=b['subject'];me=f['allies'][u];foe=f['visible_enemies'][e];victim=f['allies'][subject]
    other=b['helpers'][1-col] if len(b['helpers'])==2 else None;v=f['allies'].get(other,me)
    plan=route(f,u,e);old=f['actions'][ix(u)];opport=sum(gap(me,vv)<=.05 for vv in f['visible_enemies'].values())
    t=b['features'];priv=0 if u==other else 1
    raw=[1.,float(col),float(delay),float(col*delay),float(idx!=col),me[0]==73,me[0]==74,me[0]==4,foe[0]==73,foe[0]==4,
         victim[0]==4, v[0]==73,hp(me)/MAX_HP[me[0]], hp(victim)/MAX_HP[victim[0]],hp(foe)/MAX_HP[foe[0]],
         (plan['eta'] if plan else 10.)/8, min(2.,abs(gap(me,foe)-gap(v,foe))/5),
         t['pressure']/3,t['visible']/4,t['helpers']/4,opport/2,me[4]/24,
         float(old>=6),float(old==1),float(plan and plan['action']==old),float(me[4]<=8 and old>=6),
         t[f'h{col}_cover']/3,len(f['allies'])/5, min(1.,f['step']/20)]
    raw=np.asarray(raw,dtype=float);return np.r_[raw,raw[4:]*delay,raw[4:]*col]
def cache():
    data=[r for r in read(S/'matrix.json') if r['seed']!=271200033];x=[];y=[]
    for r in data:
        with gzip.open((ROOT/r['path']).with_name('trace.jsonl.gz'),'rt') as fd:
            fr=next(f for f in map(json.loads,fd) if f['step']==r['anchor']['step'])
        x.append([vec(fr,r['anchor'],a) for a in ARMS])
        y.append([int(r['outcomes'][a]=='win')-int(r['outcome']=='win') for a in ARMS])
    return data,np.asarray(x),np.asarray(y)
def regress(x,y,lambda_,loss_cost):
    shape=x.shape;X=x.reshape(-1,shape[2]);target=np.where(y<0,loss_cost*y,y).ravel();scale=np.maximum(.20,X.std(axis=0))
    scale[0]=1.;z=X/scale
    lhs=z.T@z+lambda_*np.eye(z.shape[-1]);rhs=z.T@target
    return np.linalg.solve(lhs,rhs)/scale
def choose(scores,margin):
    a=scores.argmax(1);return np.where(scores[np.arange(len(a)),a]>margin,a+1,0)
def stats(r,choices):
    score=[(o['outcome']=='win', o['outcomes'][exp.ARMS[c]]=='win') for o,c in zip(r,choices)]
    return exp.factorial.metrics(score)
def main():
    data,x,y=cache();sources=np.array([r['split'] for r in data]);params=list(itertools.product((25,120,600,2400),(.85,1.20,1.75),(.0075,.025,.05)))
    splits=sorted(set(sources));oof=np.zeros(len(data),dtype=int);fold_info=[]
    def tune(mask):
        indices=np.flatnonzero(mask);groups=sources[indices];design=x[indices];labels=y[indices]
        grid=[]
        for lam,cost,margin in params:
            out=np.zeros(len(indices),dtype=int)
            for s in sorted(set(groups)):
                take=groups!=s;beta=regress(design[take],labels[take],lam,cost);out[~take]=choose(design[~take]@beta,margin)
            m=stats([data[i] for i in indices],out)
            grid.append(((m['rescue']-1.3*m['cost'],-(out!=0).sum(),lam),lam,cost,margin))
        return max(grid)[1:]
    for s in splits:
        take=sources!=s;lam,cost,margin=tune(take);beta=regress(x[take],y[take],lam,cost);oof[~take]=choose(x[~take]@beta,margin);fold_info.append([s,lam,cost,margin])
    lam,cost,margin=tune(np.ones(len(data),dtype=bool));beta=regress(x,y,lam,cost)
    full=choose(x@beta,margin)
    candidate=stats(data,oof);static=stats(data,[4]*len(data));release=candidate['wins']>=static['wins']+2 and candidate['wins']>=candidate['baseline_wins']+3
    report=dict(n=len(data),nested_leave_source_out=candidate,static=static,fit=stats(data,full),by_source=fold_info,frozen_params=[lam,cost,margin],qualified=release,weights=beta.tolist(),arms=exp.ARMS)
    (HERE/'effect_fit.json').write_text(json.dumps(report,indent=1));print({k:v for k,v in report.items() if k!='weights'})
if __name__=='__main__':main()
