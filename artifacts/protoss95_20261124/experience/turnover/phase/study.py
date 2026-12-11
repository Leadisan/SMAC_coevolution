from pathlib import Path
from importlib.util import spec_from_file_location,module_from_spec
import os,sys,json,hashlib
HERE=Path(__file__).resolve().parent
def load(name,path):
    spec=spec_from_file_location(name,path);m=module_from_spec(spec);spec.loader.exec_module(m);return m
engine=load('causal_turnover_experiment',HERE.parent/'campaign.py');n=engine.n
policy=load('causal_turnover_phase',HERE/'skill.py')
engine.HERE=engine.n.HERE=engine.runner.HERE=HERE;engine.policy=policy;policy.ix=policy.base.ix;engine.bind=policy.first
engine.FIELDS={**engine.FIELDS,'hazard':[.65,.8]};os.environ['TMPDIR']=str(HERE/'tmp')
def register(a):
    lock=n.read(engine.H/'trials/arms'/f'{engine.BASE}.json');lock.update(module=str((HERE/'skill.py').relative_to(engine.ROOT)),variant=a)
    for p in [HERE/'skill.py',HERE.parent/'skill.py',HERE.parent/'hazard.py',HERE.parent/'hazard_weights.json',HERE.parents[1]/'conditional/choices.py']+([HERE/'tree.json'] if a=='turnover_tree' else []):lock['sources'].update(n.frozen(p))
    n.write(n.arm_path(a),lock);n.verify(lock['sources'])
engine.register=register
if __name__=='__main__':
    cmd=sys.argv[1];workers=int(sys.argv[2]) if len(sys.argv)>2 else 2
    if cmd=='init':engine.init()
    if cmd=='smoke':engine.smoke()
    if cmd=='train':engine.jobs(engine.trainjobs(n.read(HERE/'train_spec.json')),workers)
    if cmd=='fit':engine.fit_data()
    if cmd=='validation':engine.validate(workers)
    if cmd=='audit':engine.audit()
