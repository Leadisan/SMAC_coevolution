"""Secondary description from saved local observations. Never used for training or selecting a policy."""
from features import *
import csv

def collect(source):
    rows=[]
    isdev=source=='dev'
    for s in SEEDS:
        d=path(s);plans=[read(d/(p+'.plan.json'))for p in 'AB']
        for stage in (['A','B','Aoff','Boff'] if isdev else ['A','B','only_old','minusPD','BB']):
            if isdev:
                key=stage+'full' if len(stage)==1 else stage
                prefix=d/(key+'.dev.json')
                z=d/(key+'.local.npz')
            else:
                prefix=Z/'held'/str(s)/(stage+'.json');z=prefix.with_suffix('.npz')
            x=read(prefix);eps=x['episodes']
            assert sha(z)==x['local_sha' if isdev else 'state']
            with np.load(z)as b:q={k:b[k]for k in b.files}
            masks=[]
            for a in plans:
                if a['invent']:
                    _,_,ev,_=signals(a['invent'],q['o'],q['av'],q['prev'],q['t'],q['lead'],blank())
                    mask=ev[0][...,1]
                else:mask=np.zeros_like(q['act'],bool)
                masks.append(mask)
            for j,v in enumerate(eps):
                ij=q['ep']==j;u,b=[z[ij]for z in masks]
                t=np.array(v['trace']);vis=np.r_[0,t[:-1,19]]
                # Both quantities are observable from the stored team trace, not policy inputs.
                five_four=(vis==1)&(t[:,0]==5)
                live=(vis>=1)&(t[:,0]==5)
                right=b.any(1);a=u.any(1)
                def first(y):return int(np.flatnonzero(y)[0])if y.any()else -1
                rows.append(dict(seed=s,stage=stage,layout=v['seed'],win=v['win'],early_G=int(a.any()),late_G=int(right.any()),same_gate=int((a&right).any()),
                  prekill=int((right&(vis==0)).any()),afterkill=int((right&(vis>0)).any()),five_four=int(five_four.any()),intact_adv=int(live.any()),
                  late_in_adv=int((right&live).any()),late_in_five_four=int((right&five_four).any()),late_first=first(right),first_adv=first(live),
                  early_positions=int(u.sum()),late_positions=int(b.sum()),both=int((u&b).sum()),either=int((u|b).sum()),
                  atlead=int((b&q['lead'][ij]).sum()),atsupport=int((b&~q['lead'][ij]).sum())))
    with (Z/(source+'_transfer.csv')).open('w',encoding='utf-8-sig')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    for k in sorted(set(v['stage']for v in rows)):
        part=[r for r in rows if r['stage']==k]
        print(source,k,len(part),{h:sum(r[h]for r in part)for h in ('win','early_G','late_G','five_four','intact_adv','late_in_adv','both','either','atlead','atsupport')},flush=True)
if __name__=='__main__':collect(sys.argv[1])
