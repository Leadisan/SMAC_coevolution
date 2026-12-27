"""Save per-layout outcomes for original Craftax P5–P7 trace matrices.
Default operation verifies local archive only, --pack needs full source trajectories.
"""
from pathlib import Path
import numpy as np
import json,hashlib,sys
here=Path(__file__).resolve().parent
def sha(b):return hashlib.sha256(b).hexdigest()
for phase in (5,6,7):
 root=here.parents[1]/'runs'/f'craft_coop_p{phase}'
 target=here/f'p{phase}.npz'
 index=here/f'p{phase}.json'
 if '--pack' in sys.argv:
  data={};mapping={}
  for f in sorted((root/'held').glob('*/*/index.json')):
   rows=json.loads(f.read_text())
   for name,rec in rows['traces'].items():
    z=f.parent/rec['file']
    assert z.parent==f.parent and z.suffix=='.npz'
    key='/'.join((*f.relative_to(root/'held').parts[:2],name))
    assert key not in data and sha(z.read_bytes())==rec['sha'],z
    with np.load(z,allow_pickle=False) as m:
     x=m['states']
     win=x[-1,:,22]
     assert np.isin(win,[0,1]).all()
     assert np.array_equal(win>0,(m['actions'][:,:,0]==9).any(0)),z
     assert win.sum()==rec['wins'],z
     data[key]=np.packbits(win.astype('u1'))
     mapping[key]=dict(src=str(z.relative_to(root)),start=sha(x[0].tobytes()),n=len(win),wins=int(win.sum()),sha=rec['sha'])
  assert data
  np.savez_compressed(target,**data)
  index.write_text(json.dumps(dict(file_sha=sha(target.read_bytes()),traces=mapping),sort_keys=True,indent=1))
 a=json.loads(index.read_text());assert a['file_sha']==sha(target.read_bytes())
 matches={}
 with np.load(target,allow_pickle=False) as m:
  assert set(m.files)==set(a['traces'])
  for key,v in a['traces'].items():
   w=np.unpackbits(m[key])[:v['n']]
   assert len(w)==v['n'] and w.sum()==v['wins']
   seed,panel,name=key.split('/')
   if panel in ('id','ood'):
    assert matches.setdefault((seed,panel),v['start'])==v['start']
 print(phase,len(a['traces']),sum(x['n']for x in a['traces'].values()),'verified',flush=True)
