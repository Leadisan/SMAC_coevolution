from persistent import job,ProcessPoolExecutor
from experiment import native,HERE,register
import sys
sys.path.insert(0,str(native.ADAPTER))
from bridge.scenarios import generate_manifest,validate_manifest
if __name__=='__main__':
 arm=sys.argv[1];m=generate_manifest(native.read(native.manifest('D'))['env_args'],128,260308000);validate_manifest(m);native.write(native.manifest('X'),m)
 for pr in ('D','V','T','U','W','H','H2','H3'):
    old=native.read(native.manifest(pr))['episodes'];assert not {e['sc2_seed'] for e in old}.intersection(e['sc2_seed'] for e in m['episodes']);assert not {e['sha256'] for e in old}.intersection(e['sha256'] for e in m['episodes'])
 if arm!='four_unit':
    assert arm=='learned_cover';native.verify(native.read(native.arm_path(arm))['sources']);assert native.read(HERE/'X_cover_freeze.json')['arm_sha']==native.sha(native.arm_path(arm))
 jobs=[('X',arm,i) for i in range(1,129)]
 with ProcessPoolExecutor(6) as pool:
    for _ in pool.map(job,jobs):pass
 print('complete',len(jobs),flush=True)
