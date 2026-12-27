from train4 import *
from records import check_record
import csv
def evaluate(s,env):
    seal=load(W/'sealed.json')
    assert seal['test']==sha(W/'test.npy')
    dest=W/'gates'/str(s)
    dest.mkdir(parents=True,exist_ok=True)
    x=np.load(W/'test.npy')
    d=root(s)
    stamp=sha(W/'gate_analysis.sha256')
    if (dest/'index.json').exists():
        assert load(dest/'index.json')['stamp']==stamp
        return
    banks={}
    models={}
    for k in ('f12','f103','f113'):
        assert seal['stages'][f'{s}/{k}']==sha(d/(k+'.json'))
        banks[k]=load(d/(k+'.json'))['bank']
        models[k]=restore(d,k)
    old=banks['f12']
    results={};cache={}
    for k in ('f103','f113'):
        final=banks[k]
        for h,g in zip(old,final):assert h['name']==g['name'] and h['features']==g['features']
        for label in ('final','pre','before','all_off','old_off','new_off','previous_gate'):
            model='f12' if label in ('pre','before')else k
            bank=[dict(v)for v in banks[model]]
            for j0,item in enumerate(bank):
                older=j0<len(old)
                if label=='before':item['gate']=final[j0]['gate']
                if label=='previous_gate'and older:item['gate']=old[j0]['gate']
                if label=='all_off'or (label=='old_off' and older)or(label=='new_off'and not older):item['gate']='0'
            token=digest([model,bank])
            name=k+'_'+label
            if token not in cache:
                rec=[batch(env,models[model],b,bank,950000+20*i,False)[1]for i,b in enumerate(np.split(x,2))]
                p=dest/(name+'.npz')
                np.savez_compressed(p,**{field:np.concatenate([u[field]for u in rec],axis=1)for field in ['states','actions']})
                states,_=check_record(p,len(x),x)
                cache[token]=dict(file=p.name,sha=sha(p),wins=int(states[-1,:,22].sum()))
            results[name]=cache[token]
    save_json(dest/'index.json',dict(stamp=stamp,results=results))
    print(s,'finished',time.time(),flush=True)
def score():
    data=[];x=np.load(W/'test.npy')
    for s in SEEDS:
        base=W/'held'/str(s)/'id'
        ref=load(base/'index.json')['traces']
        d=W/'gates'/str(s)
        row=load(d/'index.json')
        assert row['stamp']==sha(W/'gate_analysis.sha256')
        for name,rec in row['results'].items():
            k,label=name.split('_',1)
            assert rec['sha']==sha(d/rec['file'])
            f,a=check_record(d/rec['file'],len(x),x)
            assert int(f[-1,:,22].sum())==rec['wins']
            existing={'pre':'f112','final':k}
            if k=='f113':existing.update({v:v for v in ['all_off','old_off','new_off','previous_gate']})
            if label in existing:
                p=ref[existing[label]]
                g,b=check_record(base/p['file'],len(x),x)
                assert np.array_equal(f,g)and np.array_equal(a,b)
            data.append(dict(team=s,k=k,label=label,wins=rec['wins']))
    with (W/'gates.csv').open('w',encoding='utf-8-sig')as out:
        w=csv.DictWriter(out,list(data[0]));w.writeheader();w.writerows(data)
    totals={k:{l:sum(v['wins']for v in data if v['k']==k and v['label']==l)for l in sorted(set(v['label']for v in data))}for k in ['f103','f113']}
    save_json(W/'gates.json',totals)
    print(totals)
if __name__=='__main__':
    if sys.argv[1]=='score':score()
    else:
        assert jax.default_backend()=='gpu'
        st=template()
        for s in SEEDS[int(sys.argv[1])::4]:evaluate(s,st)
