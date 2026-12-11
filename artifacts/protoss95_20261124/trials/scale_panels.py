"""Register larger development blocks and corresponding unopened confirmation blocks."""
from run import n,HERE,OLD,generate_manifest,validate_manifest
import json
from pathlib import Path
def main():
    seen=set();geos=set()
    def geo(ep):
        data=ep['episode_config'];team=data['team_gen']
        return json.dumps([team['ally_team'],team['enemy_team'],data['ally_start_positions']['item'],data['enemy_start_positions']['item']],sort_keys=True)
    for d in [HERE/'manifests',OLD/'manifests',HERE.parents[1]/'cycle_20261122/protoss/manifests',HERE.parents[1]/'races_20261121/protoss/manifests']:
        for p in d.glob('*.json'):
            for e in n.read(p)['episodes']:
                seen.add(e['sc2_seed']);geos.add(geo(e))
    out={}
    for pre,count,first in [('trainbig',128,295700000),('testbig',100,295800000)]:
        for j in range(3):
            s=pre+str(j+1);p=n.manifest(s)
            if not p.is_file():
                m=generate_manifest(n.read(n.manifest('train1'))['env_args'],count,first+j*1000);validate_manifest(m)
                for e in m['episodes']:
                    assert e['sc2_seed'] not in seen and geo(e) not in geos
                    seen.add(e['sc2_seed']);geos.add(geo(e))
                n.write(p,m)
            out[s]=n.sha(p)
    n.write(HERE/'scale_protocol.json',dict(panels=out,training='384 new natural games, adding to previous 216; paired unit is a game, trajectory selectors use public data only.',test='Testbig is unobserved, separately locked when a trained policy is nominated.'))
if __name__=='__main__':main()
