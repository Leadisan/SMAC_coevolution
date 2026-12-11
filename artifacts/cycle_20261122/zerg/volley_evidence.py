from data import *
from math import dist
def rows(split):
 x=get(split,'forecast');y=get(split,'salvo_edge_17');res=[]
 for i in sorted(set(x)&set(y)):
    a=trace(split,'forecast',i);b=trace(split,'salvo_edge_17',i);f=None;different=0;first_diff=None
    for ra,rb in zip(a,b):
        if ra[3]==rb[3]:continue
        assert ra[1:3]==rb[1:3];t=ra[0];al,en=ra[1:3];changed=[f'u{j}' for j in range(5) if ra[3][j]!=rb[3][j]]
        def info(tr,true):
            nxt=tr[min(t+1,len(tr)-1)];b8=tr[min(t+6,len(tr)-1)]
            h=sum(v[2] for v in b8[1].values());fires=[]
            for a0 in changed:
                if a0 in nxt[1]:fires.append([a0,bool(al[a0][0]!=9 and nxt[1][a0][3]>max(0,al[a0][3]-8)+.26)])
            return dict(next_fired=fires,own_hp_6=round(h,1),n_ally_6=len(b8[1]),visible_enemy_6=len(b8[2]))
        f=dict(t=t,n=len(al),e=len(en),actors=changed,types=[al[k][0] for k in changed],base=[ra[3][int(k[1:])] for k in changed],candidate=[rb[3][int(k[1:])] for k in changed],cd=[al[k][3] for k in changed],hp=[al[k][2] for k in changed],base_next=info(a,False),new_next=info(b,True),score=rb[4].get('score_gain'))
        break
    diff=(y[i]['outcome']=='win')-(x[i]['outcome']=='win')
    res.append(dict(index=i,seed=x[i]['seed'],base=x[i]['outcome'],new=y[i]['outcome'],diff=diff,first=f))
 return res
if __name__=='__main__':
 out=rows('refine')+rows('blinddev');(D/'volley_dev_pairs.json').write_text(json.dumps(out,indent=2))
 for w in (-1,0,1):
    p=[r for r in out if r['diff']==w];f=[a['first'] for a in p if a['first']];print(w,len(p),len(f),[(r['seed'],r['first']['base'],r['first']['candidate'],r['first']['types'],r['first']['base_next']['next_fired'],r['first']['new_next']['next_fired']) for r in p if r['first']][:8])
