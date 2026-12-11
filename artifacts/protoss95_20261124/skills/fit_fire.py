import gzip,json
from pathlib import Path
import numpy as np
from fire_features import features,NAMES
from fit_movement import tree
from movement_estimate import predict
H=Path(__file__).resolve().parent
ARC=H.parents[2]/'artifacts/cycle_20261122/protoss/games';NEW=H.parent/'trials/games'
def load(root,stages):
    x=[];y=[]
    for stage in stages:
        for p in sorted((root/stage/'giant_cover_switch').glob('*/1/trace.jsonl.gz')):
            with gzip.open(p,'rt') as fd:frames=list(map(json.loads,fd))
            for i,(f,g) in enumerate(zip(frames,frames[1:])):
                for a,u in f['allies'].items():
                    if a not in g['allies']:continue
                    cmd=f['actions'][int(a[1:])]
                    if cmd!=1 and cmd<6:continue
                    vec=features(frames[i-1] if i else None,f,a,cmd)
                    if vec is None:continue
                    x.append(vec);y.append(int(g['allies'][a][4]>max(0.,u[4]-8)+.4))
    return np.array(x),np.array(y,float)
def main():
    x,y=load(ARC,('learn','dev'));z,l=load(NEW,('train1','train2','train3'))
    tr=tree(x,y[:,None]);pr=np.array([predict(tr,v)[0] for v in z]);physical=(z[:,2]<=8)&(z[:,3]<=.02)
    def metrics(mask):
        return {'n':int(sum(mask)),'released':int(l[mask].sum()),'model_brier':float(np.mean((pr[mask]-l[mask])**2)),'eligibility_brier':float(np.mean((physical[mask]-l[mask])**2)),'model_accuracy':float(np.mean((pr[mask]>=.5)==l[mask]))}
    obj={'tree':tr,'inputs':NAMES,'fit_decisions':len(x),'evaluation':{'all':metrics(np.ones(len(z),bool)),'ready_in_native_reach':metrics(physical),'stop':metrics(z[:,1]==1),'explicit_attack':metrics(z[:,1]==0)}}
    (H/'fire_tree.json').write_text(json.dumps(obj,indent=2));print(obj['fit_decisions'],obj['evaluation'])
if __name__=='__main__':main()
