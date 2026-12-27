"""Descriptive diagnostics after the timing test. No policy changes."""
from common4 import *
from evidence4 import progress
from records import check_record
import csv,math
def same_state():
    data=[]
    for g in range(4):data.extend(csv.DictReader((W/f'replay_probe{g}.csv').open(encoding='utf-8-sig')))
    result={}
    for left,right in sorted({(r['left'],r['right']) for r in data}):
        result[left+'-'+right]=out={}
        for j in (-1,0,1,2):
            matched=[r for r in data if (r['left'],r['right'],int(r['role']))==(left,right,j)]
            assert len(matched)==len({v['team']for v in matched})==32
            val=lambda k:sum(float(r[k])for r in matched)
            pct=lambda k:round(val(k)*100/val('decisions'),3)
            norm=math.sqrt(val('left_sq')*val('right_sq'))
            out[str(j)]=dict(n=int(val('decisions')),agreement=pct('same'),base_only=pct('same_base'),left_switch=pct('left_changed'),
                    right_switch=pct('right_changed'),both_same_switch=pct('same_change'),cosine=round(val('prod')/norm,4)if norm else None)
    return result
def trial(s):
    base=W/'held'/str(s)/'id'
    idx=load(base/'index.json')['traces']
    x=np.load(W/'test.npy')
    results={}
    for k in ['base','f111','f112','f113','f003','f013','f103','m113','m003','foreign3','ppo3','new_off']:
        p=base/idx[k]['file']
        assert sha(p)==idx[k]['sha']
        f,a=check_record(p,len(x),x)
        st=progress(f)
        won=f[-1,:,22].astype(bool)
        double=(f[:,:,56]>1).any(0)
        assert not(won&double).any()
        delivered=st[-1,:,3].astype(bool)
        category=np.select([won,~delivered,double,~f[-1,:,17].astype(bool)], [0,1,2,3],default=4)
        results[k]=dict(win=won,mined=st[-1,:,2],delivery=delivered,overlap=double,overlap_delivered=double&delivered,
                    ready=(f[:,:,[16,17,18]].all(2)).any(0),end_both=(f[-1,:,17]&f[-1,:,18]),cause=category,
                    warrior=(a[:,:,0]==10).any(0),forager=(a[:,:,1]==10).any(0))
    return results
def main():
    import multiprocessing
    with multiprocessing.Pool(6)as p:
        d=p.map(trial,SEEDS)
    stats={};pairs={}
    for a in d[0]:
        stats[a]={k:sum(int(row[a][k].sum())for row in d)for k in d[0][a]if k!='cause'}
        stats[a]['delivered_loss']=stats[a]['delivery']-stats[a]['win']
    for a,b in [('f113','f103'),('f113','f003'),('f113','f013'),('f113','m113'),('m113','m003'),('f113','foreign3'),('f113','new_off')]:
        def count(x,y):return sum((np.bincount(row[y]['cause'][row[x]['win']],minlength=5)for row in d)).tolist()
        saved=count(a,b);lost=count(b,a)
        pairs[a+'-'+b]=dict(saved=saved,lost=lost,net=(np.array(saved)-lost).tolist())
    out=dict(totals=stats,pairs=pairs,categories=['both_win','undelivered','overlap_after_delivery_or_before','no_wood_after_delivery','have_wood_unforged'],same_state=same_state())
    save_json(W/'mechanism.json',out)
    for k in ['base','f111','f112','f103','f113','f003','m003','m113']:print(k,stats[k])
    for k,v in pairs.items():print(k,v)
    for k,v in out['same_state'].items():print(k,v['-1'])
if __name__=='__main__':main()
