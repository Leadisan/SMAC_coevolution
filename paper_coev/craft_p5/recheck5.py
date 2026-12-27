"""Small independent recheck from held trace files and frozen decisions."""
from choices import *
import csv
def check():
    totals=load(W/'scores.json')
    def idx(s,p):return load(W/f'held/{s}/{p}/index.json')['traces']
    def read(s,p,k):
        data=idx(s,p)[k]
        file=W/f'held/{s}/{p}'/data['file']
        f=np.load(file)['states']
        assert data['wins']==int(f[-1,:,22].sum())
        return f
    u={}
    outcomes={}
    hits=[]
    primary=[]
    for s in SEEDS:
        q=load(root(parent(s))/'plans/units.json')
        u[s]={}
        for draw in (0,1):
            xp={name:idx(s,'extra')[str(draw)+'_'+name]['wins'] for name in q['pool']}
            g=q['gpt'][str(s)];p=next(k for k,v in q['pool'].items()if not v['bank'])
            hits.append(dict(s=s,draw=draw,top=int(xp[g]==max(xp.values())),ties=sum(v==max(xp.values())for v in xp.values())))
            assert g==q['shared']
            u[s][draw]=(xp[g]-xp[p])/(B*(draw+1))
        raw=idx(s,'id')
        card=load(root(s)/'plans/rank.json')
        ys={k:v['wins'] for k,v in raw.items()}
        ys['rankGPT']=ys[card['gpt'][0]]
        ys['rankStat']=ys[card['stat'][0]]
        outcomes[s]=ys
        for k in ['open3','late3','stats3','full3','dG','dX','dS','matched3','base']:
            read(s,'id',k)
    for k in outcomes[SEEDS[0]]:
        assert sum(v[k]for v in outcomes.values())==totals['id'][k]['wins']
    for k,k1,k2 in [('own_x','dG','dX'),('generation','dG','dS'),('selection','rankGPT','rankStat'),('pre','full3','open3'),('late','full3','late3'),('stats','full3','stats3')]:
        v=totals['primary'][k]
        delta=np.array([outcomes[s][k1]-outcomes[s][k2]for s in SEEDS]).reshape(-1,2)
        assert v['saved']-v['lost']==delta.sum()
        assert v['positive']==(delta.sum(1)>0).sum()
    g=np.array([u[s][1] for s in SEEDS]).reshape(-1,2)
    assert abs(100*np.diff(g,axis=1).mean()-totals['aux']['same_skill_interaction']['pp'])<1e-5
    print('single item top by draw',[(sum(r['top']for r in hits if r['draw']==i),max(r['ties'] for r in hits if r['draw']==i))for i in [0,1]])
    print('interaction',g.mean(0)*100,'positive',int((np.diff(g,axis=1)>0).sum()))
    for k in ['open1','full2','full3']:
        row=read(25201,'id',k)
        dev=np.load(root(25201)/(k+'_dev.npz'))['states']
        print(k,'double supply dev/test, test wins',[(z[:,:,56]>1).any(0).sum().item() for z in [dev,row]],row[-1,:,22].sum())
    print('verified')
if __name__=='__main__':check()
