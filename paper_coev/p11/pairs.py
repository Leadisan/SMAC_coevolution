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
        assert sha(base/'B.json')==seal['stages'][f'{s}/B']
        import shutil
        p=read(base/'B.json')
        assert sha(base/'B.pt')==p['ck']
        validate(p['bank'],p['tactics'])
        shutil.copyfile(base/'B.pt',d/'B.pt')
        save(d/'B.json',dict(p,source='B'))
        record[f'{s}/B']=sha(d/'B.json')
    save(Z/'parents.json',dict(phases=record,old=sha(OLD/'sealed.json')))
def verify_parent(s,p):
    d=path(s);r=read(Z/'parents.json')
    assert r['old']==sha(OLD/'sealed.json') and r['phases'][f'{s}/{p}']==sha(d/(p+'.json'))
    y=read(d/(p+'.json'))
    assert sha(d/(p+'.pt'))==y['ck']==sha(OLD/str(s)/(y['source']+'.pt'))
    return y

def probe(vec,s,p='B'):
    d=path(s)
    assert not (Z/'sealed.json').exists()
    flag=d/(p+'.diag.json')
    if flag.exists():return
    for remove in (False,True):
        first,n=DEVFIRST,32
        label=p+('off' if remove else 'full')
        row=verify_parent(s,p) if p=='B' else read(d/'I.json')
        assert sha(d/(p+'.pt'))==row['ck']
        lib,tac=row['bank'],row['tactics']
        cut=0 if p=='B' else len(read(d/'B.json')['bank'])
        if remove:tac=off(tac,[v['name']for v in lib[cut:]])
        file=d/(label+'.dev.json')
        if file.exists():continue
        states=[]
        def observe(o,av,prev,tick,lead,j,live,act,eps):
            states.append(dict(o=o[live],av=av[live].astype('int8'),prev=prev[live].astype('int8'),t=np.full(len(live),tick,'i'),
                        lead=lead[live],ep=np.asarray(live,'i')+j,act=act[live].astype('int8')))
        ans=evaluate(vec,s,p,lib,tac,first,n,collect_profiles=label in ['Ifull','Bfull'],observe=observe)
        archive=d/(label+'.local.npz')
        np.savez_compressed(archive,**{k:np.concatenate([v[k]for v in states])for k in states[0]})
        eps,profiles=ans if isinstance(ans,tuple)else(ans,{})
        assert len(eps)==n and all(e['win'] in [0,1] for e in eps)
        save(file,dict(label=label,phase=p,ck=row['ck'],cfg=digest([lib,tac]),local_sha=sha(archive),episodes=eps,profiles=profiles))
    files=sorted(d.glob(p+'*.dev.json'));assert len(files)==2
    seq=[[e['initial_state_hash'] for e in read(f)['episodes']]for f in files ]
    assert all(z==seq[0]for z in seq)
    if p=='I':assert seq[0]==[e['initial_state_hash']for e in read(d/'Bfull.dev.json')['episodes']]
    save(flag,{f.name:sha(f)for f in files})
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
