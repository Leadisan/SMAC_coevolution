from study import *
sys.path.insert(0,str(native.ADAPTER))
from bridge.scenarios import generate_manifest,validate_manifest
if __name__=='__main__':
 original=native.read(native.manifest('dev'));env=original['env_args'];picks={'learn':(96,272300000),'check':(128,272301000),'fresh':(96,272302000)}
 prior={e['sc2_seed'] for f in (HERE/'manifests').glob('*.json') if f.stem not in picks for e in native.read(f)['episodes']}
 for key,(n,offset) in picks.items():
    m=generate_manifest(env,n,offset);validate_manifest(m);ids={x['sc2_seed'] for x in m['episodes']};assert not prior&ids;prior.update(ids);native.write(native.manifest(key),m)
 native.write(HERE/'seed_partition_addendum.json',dict(reason='Original dev reserved numeric seeds overlap Terran official IDs across race; kept as earlier within-Protoss pilot only. No data from these splits may be offered to cross-race GLM or aggregated across races. Old verify queue retired. Future discovery/confirmation exclusively uses 2723 prefixes; official Protoss benchmark remains 2713 A/B/C.',new=picks,protoss_formal=FORMAL))
