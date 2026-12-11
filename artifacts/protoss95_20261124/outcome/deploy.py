from pathlib import Path
import importlib.util,sys
from importlib.util import spec_from_file_location,module_from_spec
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
encoder_spec=spec_from_file_location('outcome_public_encoder',HERE/'encode.py')
encode=module_from_spec(encoder_spec);encoder_spec.loader.exec_module(encode)
observe=encode.base.observe
spec=importlib.util.spec_from_file_location('outcome_forward',HERE.parent/'skills/policy.py')
prior=importlib.util.module_from_spec(spec);spec.loader.exec_module(prior)
class TeamPolicy:
    def __init__(self,variant):
        self.inc=prior.giant_cover_switch.TeamPolicy('giant_cover_switch');self.opt=prior.Option('forward_model')
        with np.load(HERE/'model.npz') as model:self.par={k:model[k] for k in model}
        self.variant=variant;self.telemetry={}
    def values(self,x):
        p=self.par;z=np.clip((np.asarray(x,dtype='f')-p['mean'])/p['sd'],-8.,8.)
        # Explicit row products avoid initializing a multi-thread BLAS team inside SC2 workers.
        for k in range(3):
            z=np.einsum('bi,ij->bj',z,p['w'+str(k)],optimize=False)+p['b'+str(k)]
            if k<2:z=z/(1.+np.exp(-np.clip(z,-24,24)))
        return z[:,0]+.50*z[:,1]
    def act(self,payload,base):
        old=self.inc.act(payload,base);s=payload['state'];ref=self.opt.act(s,old);foes=s['visible_enemies']
        if not foes:return ref
        frame=observe(s);ctx=encode.context(frame);initial=tuple(ref);pool={initial:0.}
        if ref!=old:pool[tuple(old)]=.12
        if self.variant!='return_gate':
            for a,u in frame['allies'].items():
                i=int(a[1:])
                if self.variant=='return_end' and len(frame['allies'])>3:continue
                targets=[6+int(e[1:]) for e in foes if s['relations'][a][e]['smac_attack_available']]
                moves=[int(m) for m in s['movement_candidates'][a]] if (u[4]>8 or not targets) else []
                for cmd in targets+moves+[1]:
                    if cmd==ref[i]:continue
                    op=list(ref);op[i]=cmd;key=tuple(op)
                    if key not in pool:pool[key]=.28
        if len(pool)==1:return ref
        plans=list(pool)
        v=self.values([encode.representation(frame,a,ctx) for a in plans])
        best=max(range(len(v)),key=lambda i:v[i]-pool[plans[i]])
        self.telemetry={'alternatives':len(v),'changed':best!=0,'advantage':round(float(v[best]-v[0]),3)}
        return list(plans[best])
