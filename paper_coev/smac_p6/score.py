from core import *
import csv
def write(n,rows):
    with (Z/n).open('w',encoding='utf-8-sig')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def score():
    stamp=sha(Z/'sealed.json')
    assert read(Z/'sealed.json')['analysis']==sha(Z/'analysis.sha256')
    assert (Z/'logs/blind.exit').read_text().strip()=='0'
    variants=ARMS+['base']
    lines=[];programs=[]
    episodes={}
    for s in SEEDS:
        for a in variants:
            out=read(Z/'held'/str(s)/(a+'.json'))
            assert out['stamp']==stamp and out['seed']==s and out['variant']==a
            rows=out['episodes']
            assert [e['seed']for e in rows]==list(range(3810000,3810000+TEST))
            rl=[]
            for e in rows:
                t=np.array(e['trace'])
                see=np.where(t[:,1]>0)[0]
                focus=np.where(t[:,4]>=2)[0]
                assert len(t)>0 and e['win'] in (0,1) and e['wide']==bool(e['seed']%2)
                line=dict(seed=s,arm=a,layout=e['seed'],wide=int(e['wide']),initial=e['initial_state_hash'],win=e['win'],
                    ticks=len(t),sight=int(see[0])if len(see)else -1,focus=int(focus[0])if len(focus)else -1,
                    early=int(np.any((t[:,0]==5)&(t[:,4]>=2))),same=int(bool(len(focus))))
                rl.append(line);lines.append(line)
            episodes[s,a]=rl
            if a in ARMS[:-1]:
                for r in [1,2,3]:
                    k=key(a,r)
                    stage=read(path(s)/(k+'.json'))
                    p=read(path(s)/'plans'/(k+'.json'))
                    programs.append(dict(seed=s,arm=a,period=r,node=k,added=len(p['invent']),revised=len(p['revise']),
                        features=len(stage['weights']),updated=sum(v>0 for v in stage['weight_update']),
                        used=sum(uses[1]>0 for uses in stage['usage']),total=len(stage['usage']),
                        dev_wins=sum(e['win']for e in stage['dev'])))
    h=[e['initial']for e in episodes[SEEDS[0],'base']]
    assert len(set(h))==TEST and not set(h).intersection(read(Z/'sealed.json')['dev'])
    assert all([e['initial']for e in v]==h for v in episodes.values())
    assert [x['win']for x in episodes[SEEDS[0],'base']]==[x['win']for x in episodes[SEEDS[-1],'base']]
    write('episodes.csv',lines);write('programs.csv',programs)
    def attr(a,k):return np.array([[e[k]for e in episodes[s,a]]for s in SEEDS])
    def count(a):
        w=attr(a,'win');f=attr(a,'early')
        return dict(wins=int(w.sum()),total=int(w.size),pct=round(w.mean()*100,4),by_seed=w.sum(1).tolist(),wide=int(w[:,1::2].sum()),compact=int(w[:,::2].sum()),
            focus=int(attr(a,'same').sum()),early=int(f.sum()),early_wins=int((w*f).sum()),unique_starts_wins=int(w[:3].sum()),ticks=round(float(attr(a,'ticks').mean()),2))
    def diff(k):
        x={a:attr(a,k)for a in variants}
        d={a:x['11']-v for a,v in x.items() if a!='11'}
        d['interaction']=x['11']-x['10']-x['01']+x['00']
        return {a:dict(net=int(y.sum()),pp=round(y.mean()*100,4),saved=int((y>0).sum()),lost=int((y<0).sum()),by_seed=y.sum(1).tolist())for a,y in d.items()}
    res=dict(stats={a:count(a)for a in variants},vs=diff('win'),early=diff('early'),initials_verified=len(lines))
    save(Z/'outcomes.json',res);print(res)
if __name__=='__main__':score()
