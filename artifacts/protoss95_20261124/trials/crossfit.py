from collections import defaultdict
import json,sys,math
from decision import BASE,HERE,opening,take
from dispatch_fit import sample,fit
from learn import location,frames,build
from cross import REF
def total(g,l):
    return sum(g)-sum(l)-.4*math.sqrt(sum(g)+sum(l))-.3*sum(max(0,b-a) for a,b in zip(g,l))
if __name__=='__main__':
    stages,name=sys.argv[1:3];stages=stages.split(',')
    data=sum([sample(s,[REF]) for s in stages],[])
    wins=sum(r['base'] for r in data)
    for r in data:
        t=frames(location(r['panel'],BASE,r['i']))[0]
        r['opening']=opening(t['allies'],t['visible_enemies'])
    order,details,action=fit(data,[REF])
    candidates=[]
    def result(kind,mode,g,l,details=None):
        vals=dict(kind=kind,g=g,l=l,score=total(g,l),change=sum(g)-sum(l),mode=mode)
        if details:vals.update(details)
        candidates.append(vals)
    def gains(ss):
        return [sum(v==1 for v in sub) for sub in ss],[sum(v==-1 for v in sub) for sub in ss]
    panel=[[r for r in data if r['panel']==s] for s in order]
    result('all',{'kind':'all'},*gains([[r['d'][REF] for r in group] for group in panel]))
    for depth in (1,2):
        for minleaf in (12,28):
            changes=[]
            for s,group in zip(order,panel):
                tree=build([r for r in data if r['panel']!=s],'opening',None,depth,minleaf)
                changes.append([r['d'].get(take(tree,r['opening']),0) for r in group])
            model=dict(kind='opening',tree=build(data,'opening',None,depth,minleaf))
            result('opening',model,*gains(changes),dict(depth=depth,minleaf=minleaf))
    am=dict(kind='action',trees=action['trees'],risk=action['risk'],threshold=action['threshold'])
    result('action',am,action['gains'],action['lost'],dict(depth=action['depth'],minleaf=action['minleaf']))
    best=max(candidates,key=lambda x:(x['score'],x['change'],x['kind']=='all'))
    output=HERE/'models';report=dict(stages=order,n=len(data),basewins=wins,cv=candidates,winner=best)
    for file,obj in ((name+'.json',best['mode']),(name+'_cross_fit.json',report)):
        path=output/file
        if path.is_file():assert json.loads(path.read_text())==obj
        else:path.write_text(json.dumps(obj,indent=2))
    import run
    for library in ('forward_model',REF):
        locks={}
        for a in (BASE,library,REF):
            p=run.n.arm_path(a);locks.update(run.n.read(p)['sources']);locks.update(run.n.frozen(p))
        for p in (HERE/'cross.py',HERE/'crossfit.py',HERE/'decision.py',HERE/'dispatch.py',HERE/'dispatch_fit.py',HERE/'learn.py',output/(name+'.json')):locks.update(run.n.frozen(p))
        arm=f'{name}_'+('k0' if library=='forward_model' else 'k1')
        run.n.write(run.n.arm_path(arm),dict(module=str((HERE/'cross.py').relative_to(run.ROOT)),variant=f'{name}-{library}',sources=locks))
    print('N',len(data),'baseline',wins,'reference-cv',candidates[0]['change'],'selected',best['kind'],best['change'],best['g'],best['l'])
