"""Post hoc P7 SMACv2 deployment and trained contrast by fixed starting strata."""
from pathlib import Path
import numpy as np,json,csv
from paper_coev.craft_p7.paired7 import summarize
z=Path(__file__).resolve().parents[1]/'runs'/'smac_p7'
with (z/'episodes.csv').open(encoding='utf-8-sig')as f:
    rows=[r for r in csv.DictReader(f) if r['tag']=='id']
def panel(k):
    rr=sorted([r for r in rows if r['arm']==k],key=lambda r:(r['seed'],r['layout']))
    return np.array([int(r['win']) for r in rr]).reshape(8,80)
blocks=[np.array(s)for s in [[0,3,6],[1,4,7],[2,5]]]
full=panel('11')
data={}
groups=[np.arange(k,80,4)for k in range(4)]
for key in ['10','01','open','ppo','noD','noT']:
    diff=full-panel(key)
    balanced={name:diff[:,np.concatenate([groups[j]for j in ids])] for name,ids in [('near',[0,1]),('far',[2,3]),('stalker',[0,2]),('zealot',[1,3])]}
    original={name:diff[:,a]for name,a in zip(['stalker_near','zealot_near','stalker_far','zealot_far'],groups)}
    out=summarize(original,seeds=blocks,seed=291209)
    out.update(summarize(balanced,seeds=blocks,columns=[np.arange(20),np.arange(20,40)],seed=291213))
    sector=np.where(np.arange(80)%4>=2,2,-2)
    out['far_minus_near']=summarize(dict(gap=diff*sector[None,:]),columns=groups,seeds=blocks,seed=291220)['gap']
    data[key]=out
(z/'strata.json').write_text(json.dumps(data,indent=2))
for k in data:
    print(k, ' '.join('%s %.2f [%.2f,%.2f]'%(g,data[k][g]['pp'],*data[k][g]['ci95'])for g in ['near','far','far_minus_near']))
