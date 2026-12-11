"""Predeclare a second training dataset and untouched validation set, disjoint from round one."""
from run import HERE,OLD,BASE,n,generate_manifest,validate_manifest
def main():
    cfg=n.read(n.manifest('train1'))['env_args'];taken=set();layouts=set()
    import json
    for p in (HERE/'manifests').glob('*.json'):
        for e in n.read(p)['episodes']:
            taken.add(e['sc2_seed']);layouts.add(json.dumps(e['episode_config'],sort_keys=True))
    plans={}
    for prefix,size,start in [('trainextra',48,295500000),('validextra',24,295600000)]:
        for j in range(3):
            s=prefix+str(j+1);p=n.manifest(s)
            if not p.exists():
                m=generate_manifest(cfg,size,start+j*1000);validate_manifest(m)
                for e in m['episodes']:
                    k=json.dumps(e['episode_config'],sort_keys=True)
                    assert e['sc2_seed'] not in taken and k not in layouts
                    taken.add(e['sc2_seed']);layouts.add(k)
                n.write(p,m)
            plans[s]=n.sha(p)
    n.write(HERE/'extra_protocol.json',dict(panels=plans,primary='training expansion and a separate 3x24 validation. Default final not consulted.',old_protocol=n.sha(HERE/'protocol.json')))
if __name__=='__main__':main()
