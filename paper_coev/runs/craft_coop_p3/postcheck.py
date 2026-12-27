"""Diagnostic inspired by the second round of decisions. Does not affect training."""
from score3 import *
from collections import Counter
def describe(f,a):
    # For every movement command, check that the wall was adjacent, coordinates did not change,
    # and the same person attempted at least two such movements in that episode.
    face=f[:-1,:,28:].reshape((*a.shape,4))
    into=np.take_along_axis(face,np.clip(a-1,0,3)[...,None],axis=-1)[...,0]
    delta=np.diff(f[:,:,[0,1,4,5,6,7]],axis=0).reshape((*a.shape,2))
    blocked=(a>=1)&(a<=4)&(into==1)&(delta==0).all(-1)
    stuck=(blocked.sum(axis=0)>=2).any(-1)
    overlap=(((a[:,:,0]==7)&(a[:,:,1]==8))|((a[:,:,0]==6)&(a[:,:,2]==8))).any(0)
    held_by9=((f[:10,:,17]&f[:10,:,18])>0).any(0)
    return dict(episodes=len(stuck),stuck=int(stuck.sum()),hits=int(blocked.sum()),wins=int(f[-1,:,22].sum()),overlap=int(overlap.sum()),
                materials=int(held_by9.sum()),supplied_losses=int((held_by9&(f[-1,:,22]==0)).sum()))
def main():
    values={}
    team={}
    y={}
    for s in SEEDS:
        d=W/'held'/str(s)
        rows=load(d/'index.json')['traces']
        for k in ['base','full1','full2','full3','full4','open2','open3','open4','block_new1','block_new2','block_new3','block_new4',
                    'ppo4','stats4','first4','full_off','features4','pay4']:
            f,a=check_record(d/rows[k]['file'],4096)
            stats=describe(f,a)
            if s==23102:team[k]=stats
            values.setdefault(k,Counter()).update(stats)
            y.setdefault(k,[]).append((a[:,:,0]==9).any(0).astype(np.int8))
    y={k:np.stack(v)for k,v in y.items()}
    counts=Counter()
    records=set()
    with (W/'paired.csv').open(encoding='utf-8-sig') as stream:
        for row in csv.DictReader(stream):
            ix=(SEEDS.index(int(row['team'])),int(row['layout']))
            assert ix not in records and 0<=ix[1]<4096
            records.add(ix)
            for k in ['full4','ppo4','stats4','open4']:assert int(row[k])==y[k][ix]
            counts[int(row['full4'])*10+int(row['open4'])]+=1
    assert len(records)==65536
    scores=load(W/'scores.json')
    contrasts={f'full4-{k}':y['full4']-y[k] for k in ['open4','ppo4','stats4']}
    for k,v in bootstrap(contrasts).items():
        assert summarize(contrasts[k],v)==scores['contrasts'][k]
    print('paired',counts)
    print('example',team['full2'],team['block_new2'])
    save_json(W/'postcheck.json',dict(matched={str(k):v for k,v in counts.items()},total=values,team_23102=team))
if __name__=='__main__':main()
