"""Independent preregistered second triplet. All receipts kept blind before the separate decision."""
from study import *
sys.path.insert(0,str(native.ADAPTER))
from bridge.scenarios import generate_manifest,validate_manifest
RESERVE={'holdA':271310000,'holdB':271311000,'holdC':271312000}
if __name__=='__main__':
 env=native.read(native.manifest('learn'))['env_args'];prior=collect=set()
 for p in (HERE/'manifests').glob('*.json'):
    if p.stem not in RESERVE and not p.stem.startswith('round2_reference'):prior.update(x['sc2_seed'] for x in native.read(p)['episodes'])
 for s,k in RESERVE.items():
    m=generate_manifest(env,100,k);validate_manifest(m);idx={e['sc2_seed'] for e in m['episodes']};assert len(idx)==100 and not(idx&prior);prior.update(idx);native.write(native.manifest(s),m)
 native.write(HERE/'round2_preallocation.json',dict(panels=RESERVE,n_each=100,scope='Three fresh independent random environmental seed strata. Full native standard protocol, any next candidate requires independent development evidence. No formal outcome or trace used for tuning.'))
