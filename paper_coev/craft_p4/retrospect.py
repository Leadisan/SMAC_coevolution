"""P3 failure composition and transfer; read only, no reuse of any P3 policy."""
from common4 import *
p=W.parent/'craft_coop_p3'
def plays(s,k):
    d=p/'held'/str(s)
    q=load(d/'index.json')['traces'][k]
    fn=d/q['file']
    assert sha(fn)==q['sha']
    with np.load(fn)as z:
        f,a=z['states'],z['actions']
    done=f[-1,:,22].astype(bool)
    held=(f[:10,:,17]&f[:10,:,18]).any(0)
    station=f[:10,:,16].any(0)
    same=(f[1:,:,:2]==f[:-1,:,:2]).all(2)
    stuck=sum((a[:,:,0]==i)&(f[:-1,:,27+i]==1)for i in range(1,5))>0
    moves=(a[:,:,0]>=1)&(a[:,:,0]<=4)
    return dict(done=done,held=held,never=~station,wall=stuck.sum(0)>=2,blocked=(same&moves).sum(0)>=2)
seeds=list(range(23101,23117))
results={}
raw={}
for k in ['open1','open3','full2','full3','open4','full4','late4','yoked4']:
    a=[plays(s,k)for s in seeds]
    q={v:np.stack([x[v]for x in a])for v in a[0]}
    raw[k]=q
    lost=~q['done']
    results[k]=dict(wins=int(q['done'].sum()),losses=int(lost.sum()),
        lost_despite_materials_by9=int((q['held']&lost).sum()),lost_despite_materials_no_table=int((q['held']&lost&q['never']).sum()),
        losses_with_two_wall_moves=int((lost&q['wall']).sum()),losses_with_two_blocked_moves=int((lost&q['blocked']).sum()))
for k in ['full2','late4']:
    a=[load(p/str(s)/'plans'/(k+'.json'))for s in seeds]
    results[k].update(wall_mentioned=sum('wall' in f['diagnosis'].lower()for f in a),adjacency_used=sum(any(role+direction in str(f['invent']) for role in 'wfm'for direction in ['left','right','up','down']) for f in a))
for k in ['full4','late4','yoked4','open4']:
    base=raw['open3']
    recovered=raw[k]['done']&~base['done']
    results[k].update(recovered_from_open3=int(recovered.sum()),recovered_wall=int((recovered&base['wall']).sum()),
                      recovered_materials=int((recovered&base['held']).sum()))
save_json(W/'P3_recheck.json',results)
print(json.dumps({k:results[k] for k in ['open3','late4','full2']},indent=1))
