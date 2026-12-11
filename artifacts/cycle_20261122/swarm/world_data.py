from world_features import *
from collections import defaultdict
import json,gzip,random,hashlib
OLD=HERE.parents[1]/'races_20261121/zerg/games'
def collect():
    schedules=defaultdict(list)
    for split in ('dev','refine','devB','devC','devD'):
        for f in (OLD/split).glob('*/*/result.json'):
            d=json.loads(f.read_bytes());schedules[d['seed']].append(f)
    rand=random.Random(534);buf=[];xs=[];ys=[];ms=[];groups=[];seen=set()
    def dump():
        if not buf:return
        x0,x1,a,out,mask,s=zip(*buf);xs.append(encode(np.stack(x0),np.stack(x1),np.stack(a)).astype(np.float16))
        ys.append(np.stack(out));ms.append(np.stack(mask));groups.extend(s);buf.clear()
    for seed,files in schedules.items():
        files=sorted(files);rand.shuffle(files);files=files[:7]
        for f in files:
            with gzip.open(f.parent/'trace.gz','rt') as src:rows=json.load(src)
            states=[frame(r[1],r[2]) for r in rows];act=[r[3] for r in rows]
            for i in range(1,len(rows)-3):
                a=states[i];p=states[i-1]
                if not a[5:,5].any():continue
                key=hashlib.blake2b(a.tobytes()+p.tobytes()+bytes(act[i]),digest_size=12).digest()
                if key in seen:continue
                seen.add(key);y=np.zeros((10,3),np.float32);mask=np.zeros_like(y)
                for col,k in enumerate((1,3)):
                    n=states[i+k]
                    y[:,col]=np.clip((a[:,3]-n[:,3])/24.,-.2,3.)
                    mask[:,col]=a[:,5]*(np.arange(10)<5)
                    # A missing enemy could have left vision. Retain only targets
                    # observed at both endpoints for damage-regression labels.
                    mask[5:,col]=a[5:,5]*n[5:,5]
                y[:5,2]=states[i+1][:5,4]>a[:5,4];mask[:5,2]=a[:5,5]*states[i+1][:5,5]
                buf.append((a,p,np.array(act[i],np.int8),y,mask,seed))
                if len(buf)>=256:dump()
    dump()
    np.savez_compressed(HERE/'native_world_train.npz',features=np.concatenate(xs),y=np.concatenate(ys).astype(np.float16),mask=np.concatenate(ms).astype(np.uint8),seeds=np.array(groups))
    print(len(groups),len(schedules),flush=True)
if __name__=='__main__':collect()
