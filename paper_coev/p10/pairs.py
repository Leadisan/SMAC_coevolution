from play import *
from paper_coev.protocol import digest
def off(tac,names):
    names=set(names)
    return dict(tac,revise_gate=[p for p in tac['revise_gate'] if p['name']not in names]+[dict(name=n,gate='0')for n in sorted(names)])
def setup():
    seal=read(OLD/'sealed.json')
    record={}
    assert not (Z/'parents.json').exists()
    for s in SEEDS:
        d=path(s);d.mkdir(exist_ok=True)
        base=OLD/str(s)
        for k in ['init1','112']:
            assert sha(base/(k+'.json'))==seal['stages'][f'{s}/{k}']
            assert sha(base/(k+'.pt'))==read(base/(k+'.json'))['ck']
        a,b=[read(base/(k+'.json')) for k in ['init1','112']]
        assert b['parent_model']==a['ck'] and b['bank'][:len(a['bank'])]==a['bank']
        assert len(b['ledger'])==12 and sum(r['steps'] for r in b['ledger'])==6144
        validate(b['bank'],b['tactics'])
        import shutil
        for parent,p,k in [('A',a,'init1'),('B',b,'112')]:
            shutil.copyfile(base/(k+'.pt'),d/(parent+'.pt'))
            weights=torch.load(d/(parent+'.pt'),map_location='cpu',weights_only=False)['w']
            assert weights.shape==(CTX_DIM,dim(p['bank']))
            save(d/(parent+'.json'),dict(s=s,phase=parent,source=k,ck=p['ck'],bank=b['bank'],tactics=b['tactics'],original_width=dim(p['bank'])))
            record[f'{s}/{parent}']=sha(d/(parent+'.json'))
    save(Z/'parents.json',dict(phases=record,old=sha(OLD/'sealed.json')))
def verify_parent(s,p):
    d=path(s);r=read(Z/'parents.json')
    assert r['old']==sha(OLD/'sealed.json') and r['phases'][f'{s}/{p}']==sha(d/(p+'.json'))
    y=read(d/(p+'.json'))
    assert sha(d/(p+'.pt'))==y['ck']==sha(OLD/str(s)/(y['source']+'.pt'))
    return y

def case(s,name):
    d=path(s)
    k='BB' if name in ('only_old','only_new','neither')else name
    r=read(d/(k+'.json'))
    lib,tac=r['bank'],r['tactics']
    n=len(read(d/'B.json')['bank'])
    if name in ('only_old','only_new','neither'):
        silence={'only_new':lib[:n],'only_old':lib[n:],'neither':lib}[name]
        tac=off(tac,[v['name']for v in silence])
    return k,lib,tac

def probe(vec,s):
    d=path(s)
    assert not (Z/'sealed.json').exists()
    if (d/'diag.json').exists():return
    for label,p,first,n,remove in [('anchor','A',ANCHOR,24,False),('Afull','A',DEVFIRST,32,False),('Aoff','A',DEVFIRST,32,True),('Bfull','B',DEVFIRST,32,False),('Boff','B',DEVFIRST,32,True)]:
        row=verify_parent(s,p)
        lib,tac=row['bank'],row['tactics']
        if remove:tac=off(tac,[v['name']for v in lib])
        file=d/(label+'.dev.json')
        if file.exists():continue
        states=[]
        def observe(o,av,prev,tick,lead,j,live,act,eps):
            states.append(dict(o=o[live],av=av[live].astype('int8'),prev=prev[live].astype('int8'),t=np.full(len(live),tick,'i'),
                        lead=lead[live],ep=np.asarray(live,'i')+j,act=act[live].astype('int8')))
        ans=evaluate(vec,s,p,lib,tac,first,n,collect_profiles=label in ['Afull','Bfull'],observe=observe)
        archive=d/(label+'.local.npz')
        np.savez_compressed(archive,**{k:np.concatenate([v[k]for v in states])for k in states[0]})
        eps,profiles=ans if isinstance(ans,tuple)else(ans,{})
        assert len(eps)==n and all(e['win'] in [0,1] for e in eps)
        save(file,dict(label=label,phase=p,ck=row['ck'],cfg=digest([lib,tac]),local_sha=sha(archive),episodes=eps,profiles=profiles))
    files=sorted(d.glob('*.dev.json'));assert len(files)==5
    seq=[[e['initial_state_hash'] for e in read(f)['episodes']]for f in files if f.name!='anchor.dev.json']
    assert all(z==seq[0]for z in seq)
    save(d/'diag.json',{f.name:sha(f)for f in files})
    print('diagnosed',s,time.time(),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='setup':setup()
    else:
        assert device.type=='cuda'
        i=int(sys.argv[1]);vec=StrictVec(N,base_seed=501000+i*100)
        try:
            for s in SEEDS[i::9]:probe(vec,s)
        finally:vec.close()
        print('complete',i,time.time(),flush=True)
