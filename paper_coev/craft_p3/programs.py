"""Read-only vector expressions. No eval, code execution, attribute access, imports, assignment or loops."""
import ast,functools
from common3 import *
NAMES=('ty tx ly lx fy fx my mx dt dl df dm faceT faceL faceF faceM near wood stone fw ms cut win reqW reqS '
       'wdir fdir mdir wleft wright wup wdown fleft fright fup fdown mleft mright mup mdown').split()
FUN={'min':np.minimum,'max':np.maximum,'abs':np.abs,'where':np.where,'sign':np.sign}
OPS={ast.Add:np.add,ast.Sub:np.subtract,ast.Mult:np.multiply,ast.BitAnd:np.logical_and,ast.BitOr:np.logical_or,
     ast.Gt:np.greater,ast.Lt:np.less,ast.GtE:np.greater_equal,ast.LtE:np.less_equal,ast.Eq:np.equal,ast.NotEq:np.not_equal,
     ast.USub:np.negative,ast.Not:np.logical_not,ast.Invert:np.logical_not,ast.UAdd:np.positive,ast.And:np.logical_and,ast.Or:np.logical_or}
@functools.lru_cache(None)
def parse(s):
    tr=ast.parse(s.strip(),mode='eval').body
    if sum(1 for _ in ast.walk(tr))>600:raise ValueError('split overlong expression')
    return tr
def interpret(n,d):
    E=lambda z:interpret(z,d)
    if isinstance(n,ast.Constant)and type(n.value)in (int,bool,float)and abs(n.value)<=1e6:return np.float32(n.value)
    if isinstance(n,ast.Name):return d[n.id]
    if isinstance(n,ast.BoolOp):return np.asarray(functools.reduce(OPS[type(n.op)],map(E,n.values)),np.float32)
    if isinstance(n,ast.UnaryOp):return np.asarray(OPS[type(n.op)](E(n.operand)),np.float32)
    if isinstance(n,ast.BinOp):return np.asarray(OPS[type(n.op)](E(n.left),E(n.right)),np.float32)
    if isinstance(n,ast.Compare):
        a=E(n.left)
        z=True
        for op,b in zip(n.ops,n.comparators):
            b=E(b)
            z=np.logical_and(z,OPS[type(op)](a,b))
            a=b
        return np.asarray(z,dtype=np.float32)
    if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id in FUN and not n.keywords:
        args=list(map(E,n.args))
        k=n.func.id
        if k in ('min','max')and len(args)>=2:return functools.reduce(FUN[k],args)
        if len(args)!=(3 if k=='where' else 1):raise ValueError(k+' arity')
        return FUN[k](*args)
    raise ValueError('invalid expression: '+ast.dump(n)[:100])
def expr(s,d):
    with np.errstate(over='raise',invalid='raise'):
        v=np.asarray(interpret(parse(s),d),np.float32)
        if not np.isfinite(v).all():raise ValueError('nonfinite expression')
        return v
def vars_at(f,prefix=''):
    return {prefix+k:v[:,None,None] for k,v in zip(NAMES,f.astype(np.float32).T)}
def settings(f,t,start,prev):
    d=vars_at(f)
    d.update(start)
    d.update(t=np.float32(t),role=np.arange(3,dtype=np.float32)[None,:,None],prev=prev[:,:,None].astype(np.float32))
    d.update({k:np.float32(i) for i,k in enumerate(ACT)})
    return d
def extend(old,plan):
    bank=[dict(x) for x in old]
    lookup={v['name']:v for v in bank}
    for item in plan['revise']:
        entry=lookup[item['name']]
        entry['gate']=item['gate']
        entry['reward']=item['reward']
    for v in plan['invent']:
        if not v['name'].strip() or v['name'] in lookup or not v['features']:raise ValueError('new names must be unique, nonempty, with action features')
        lookup[v['name']]=v
        bank.append(dict(v))
    return bank
def dim(bank):return sum(len(v['features']) for v in bank)
def padded(bank):return ((dim(bank)+15)//16 or 1)*16
def basis(bank,d,n):
    out=np.zeros((n,3,10,padded(bank)),np.float32)
    gates=[]
    if bank:
        env=dict(d,a=np.arange(10,dtype=np.float32)[None,None,:])
        k=0
        for h in bank:
            gate=np.broadcast_to(expr(h['gate'],d)>0,(n,3,1))
            gates.append(gate[:,:,0])
            for z in h['features']:
                if not any(isinstance(node,ast.Name)and node.id=='a' for node in ast.walk(parse(z))):
                    raise ValueError('action feature must depend on a')
                v=expr(z,env).clip(-1,1)
                out[:,:,:,k]=gate*v
                k+=1
    return out,gates
def credit(bank,d,gates,a,nf):
    if not bank:return np.zeros_like(a,dtype=np.float32),[],[]
    obs=dict(d,a=a[:,:,None].astype(np.float32))
    obs.update(vars_at(nf,'n_'))
    w=[]
    events=[]
    for h,active in zip(bank,gates):
        w.append(active*np.broadcast_to(expr(h['reward'],obs),(*a.shape,1))[:,:,0].clip(-1,1))
        events.append(active&(np.broadcast_to(expr(h['success'],obs),(*a.shape,1))[:,:,0]>0))
    return np.clip(np.sum(w,axis=0),-1,1),w,events
def validate(bank):
    n=16
    f=np.random.default_rng(441).integers(0,3,size=(n,len(NAMES)))
    a=np.zeros((n,3),np.int32)
    d=settings(f,1,vars_at(f,'i_'),a)
    _,g=basis(bank,d,n)
    credit(bank,d,g,a,f)
def empty():return dict(invent=[],revise=[])
