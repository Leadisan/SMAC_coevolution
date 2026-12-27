"""Same update semantics, budgets for planning, acceptance and probes on both tasks."""
from pathlib import Path
import sys,ast,hashlib,json,os,numpy as np
V=Path(__file__).resolve().parent
W=V.parent/'runs/bicoskill_p9'
SEEDS9={'smac':list(range(31101,31119)),'craft':list(range(32101,32113))}
ARMS=['00','01','10','11','open','ppo']
CALLS=[('11',1),('11',2),('open',2),('11',3),('10',3),('01',3),('open',3)]
read=lambda p:json.loads(Path(p).read_text())
def save(p,x):
    p=Path(p);p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_suffix('.tmp'+str(os.getpid()))
    tmp.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False,separators=(',',':')))
    tmp.replace(p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def key(a,r):
    if not r:return 'base'
    return 'init1' if r==1 and a!='ppo' else a+str(r)
def node(a,r):return 'init1'if r==1 else ('joint2' if r==2 and a!='open'else a+str(r))
def tasks():
    seen=set()
    for r in [1,2,3]:
        for a in ['11','ppo','10','01','open','00']:
            k=key(a,r)
            if k not in seen:yield a,r,k
            seen.add(k)
def needs(a,r):return a!='ppo' and (a!='00' or r==1)
def blank():return dict(revise_gate=[],priority=[],route=[])
def policy(d,a,r,prev):
    lib=prev['bank'];tac=prev.get('tactics',blank())
    if needs(a,r):
        p=read(d/'plans'/(node(a,r)+'.json'))
        if r==1 or a in ['11','01','open']:lib=lib+p['invent']
        if r>1 and a in ['11','10','open']:tac={k:p[k]for k in blank()}
    return lib,tac
def switch(lib,tac,off):
    out=dict(tac);out['revise_gate']=[p for p in tac['revise_gate'] if p['name']not in off]+[dict(name=h['name'],gate='0')for h in lib if h['name']in off]
    return out
def target(lib,prof):
    if not lib:return None
    return max((h['name']for h in lib),key=lambda name:sum(int(t['flips'])for t in prof[name].values()))
def config(tag):
    regular={a:key(a,3) for a in ARMS}
    return {**regular,**({m:'113'for m in ['noT','noD','neither']}if tag=='id' else {})}
def variant(d,k,name):
    x=read(d/(k+'.json'));lib=x['bank'];tac=x['tactics']
    if name in ('noT','neither'):tac=blank()
    if name in ('noD','neither'):
        base=len(read(d/'init1.json')['bank'])
        tac=switch(lib,tac,{z['name']for z in lib[base:]})
    return lib,tac

def obj(**kw):return dict(type='object',properties=kw,required=list(kw),additionalProperties=False)
def seq(t):return dict(type='array',items=t)
string=dict(type='string')
schema=obj(diagnosis=string,prediction=string,invent=seq(obj(name=string,purpose=string,gate=string,features=seq(string),reward=string,success=string)),
           revise_gate=seq(obj(name=string,gate=string)),route=seq(obj(name=string,scale=string)),priority=seq(obj(when=string,score=string)))
def conjunction(x):
    if isinstance(x,ast.BoolOp) and isinstance(x.op,ast.And):
        return [t for part in x.values for t in conjunction(part)]
    return [ast.unparse(x).replace(' ','')]
def impossible(expr):
    terms=conjunction(ast.parse(expr.strip(),mode='eval').body)
    if not any(t in terms for t in ['shoot==0','notshoot','shoot<=0','shoot<1']):return False
    if not any(t in terms for t in ['foes>0','foes>=1','foes','foes!=0']):return False
    limit=.60 if any(t in terms for t in ['stalker','stalker==1','zealot==0']) else .2222
    import re
    return any(float(m[1])<=limit for t in terms if (m:=re.fullmatch(r'dist<=?([0-9.]+)',t)))
def accept(domain,data,answer):
    if domain=='smac':
        sys.path.insert(0,str(V/'smac')) if str(V/'smac')not in sys.path else None
        import features as sm
    else:import craft_rules as cr
    lib=data['library']
    out=dict(answer,invent=[],**blank());drops=[]
    for field in ['invent','revise_gate','route','priority']:
        for i,item in enumerate(answer[field]):
            try:
                cand=dict(out,**{field:out[field]+[item]})
                if field=='invent':
                    assert len(cand[field])<=3 and 1<=len(item['features'])<=4
                    assert item['name'].strip()==item['name'] and item['name'] and sum(item['name']==h['name']for h in lib+cand[field])==1
                else:assert lib
                if domain=='smac':
                    if impossible(item.get('gate',item.get('when','1'))):raise ValueError('incompatible legal range')
                    if field=='invent':
                        sm.validate(sm.extend(lib,dict(invent=cand[field])),blank())
                        dims=np.zeros((2,5,92),'f');av=np.ones((2,5,11),'f')
                        d,u=sm.compute(dims,av,av[:,:,0],np.arange(2));d.update(lead=d['x'],a=av[:,:,:1])
                        np.broadcast_to(sm.expr(item['success'],{**d,**{k:v for k,v in u.items() if k!='a'}}),(2,5,11))
                    else:sm.validate(lib,cand)
                else:cr.check(lib,cand,field,item)
                out=cand
            except Exception as e:drops.append([field,i,type(e).__name__,str(e)[:70]])
    return out,drops
