from study import *
sys.path.insert(0,str(native.ADAPTER))
from bridge.scenarios import generate_manifest,validate_manifest
if __name__=='__main__':
 k=272303000;env=native.read(native.manifest('learn'))['env_args'];m=generate_manifest(env,96,k);validate_manifest(m);ids={e['sc2_seed'] for e in m['episodes']}
 for p in (HERE/'manifests').glob('*.json'):
    if p.stem!='check2':assert not ids&{e['sc2_seed'] for e in native.read(p)['episodes']}
 native.write(native.manifest('check2'),m)
 for a in ['graduate','wave_duo','lure_duo']:register(a,HERE/'multiscale.py',parents=('duo_primary','lure_pulse','wave_press'))
 native.write(HERE/'second_round_development.json',dict(reason='After first official candidate froze, discovery (D/V/X and learn) found a one-beat Stalker lure, joint approach to one isolated visible target, and ready shooting in 1/2-unit endings. Test actual integrated full games against first candidate on consecutive new natural development seeds; report earlier selection and independent formal separately.',seed=k,screening_n=48,additional_n=48,primary='graduate',reference='protected_quorum',manifest=native.sha(native.manifest('check2')),sources=native.sha(native.arm_path('graduate'))))
 native.write(HERE/'warm_new_development.json',dict(workers=2,jobs=[('check2',a,i) for i in range(1,49) for a in ('protected_quorum','graduate')]))
