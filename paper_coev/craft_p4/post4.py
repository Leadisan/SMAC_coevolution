"""Additional descriptive checks. Never feed these into learning."""
from score4 import *
from math import comb
def get(s,panel,key):
    d=W/'held'/str(s)/panel
    z=load(d/'index.json')['traces'][key]
    with np.load(d/z['file'])as x:
        return x['states'],x['actions']
def post():
    scored=load(W/'scores.json')
    out={}
    missing=[]
    for arm in ARMS:
        v=[]
        for s in SEEDS:
            fields=[]
            for panel in ['id','ood']:
                f,a=get(s,panel,arm+'4')
                furthest=progress(f)[-1].sum(1)
                fields.append((furthest,(a[:,:,0]==10).any(0),(a[:,:,1]==10).any(0),
                     (f[:,:,56]>1).any(0),f[-1,:,21],f[-1,:,17],f[:,:,16].any(0)))
            x,y=[np.array(row) for row in fields]
            code=4*(f[0,:,52])+2*f[0,:,50]+f[0,:,51]
            for c in sorted(set(code)):
                j=code==c
                b,d=x[0]==5,y[0]==5
                item=dict(seed=s,source=profile(s),target=int(c),arm=arm,n=int(j.sum()),id=int(b[j].sum()),ood=int(d[j].sum()),
                    lose=int((j&b&~d).sum()),gain=int((j&d&~b).sum()),donor_change_both_win=int((j&b&d&(x[1]!=y[1])).sum()),
                    overlap=int(y[3,j].sum()),lost_after_iron_without_wood=int((j&b&(y[0]==4)&(y[5]==0)).sum()),
                    lost_after_iron_with_wood=int((j&b&(y[0]==4)&(y[5]==1)).sum()))
                for i in range(5):item[f'lost_stage{i}']=int((j&b&(y[0]==i)).sum())
                v.append(item)
        missing.extend(v)
        assert sum(t['id'] for t in v)==scored['id']['wins'][arm+'4']
        assert sum(t['ood']for t in v)==scored['ood']['wins'][arm+'4']
        out[arm]={k:sum(q[k]for q in v)for k in list(v[0])[4:]}
    write('transfer.csv',missing)
    save_json(W/'transfer.json',out)
    print('transfer',out['full'])
    for panel in ('id','ood'):
        for a in ARMS:
            if a=='full':continue
            q=scored[panel]['contrasts'][a]
            print(panel,a,q['pp'],q.get('adjusted',q['ci95']),q['positive'],q['negative'])
    for k in ['base','full1','full2','full3','full4','late4','open4']:
        rows=[v for v in csv.DictReader((W/'stages.csv').open(encoding='utf-8-sig'))if v['panel']=='id' and v['method']==k]
        print(k,[sum(int(v[a])for v in rows)for a in ['pickaxe','mined','delivered','forged','w_to_m','f_to_m','duplicate']])
if __name__=='__main__':post()
