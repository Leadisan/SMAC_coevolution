"""Offline native replay with both POVs. Never consumed by the controller."""
from run import HERE,ROOT,read,put,sha,gpath
from absl import flags
from pysc2 import run_configs
from s2clientprotocol import sc2api_pb2 as sc
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from math import dist
import gzip,json,sys
MAP=(ROOT/'smacv2/smacv2/env/starcraft2/maps/SMAC_Maps/32x32_flat.SC2Map').read_bytes()
def measure(job):
    split,arm,i=job;home=gpath(split,arm,i);src=home/'result.json';out=home/'observer.json'
    if not src.exists() or out.exists():return
    if not flags.FLAGS.is_parsed(): flags.FLAGS(['observe'])
    rows=json.load(gzip.open(home/'trace.gz','rt'));d=read(src);assert sha(home/'episode.SC2Replay')==d['replay']
    with run_configs.get(version='4.10.0').start(want_rgb=False) as ctrl:
        sides={}
        for player in (1,2):
            ctrl.start_replay(sc.RequestStartReplay(replay_data=(home/'episode.SC2Replay').read_bytes(),
                map_data=MAP,observed_player_id=player,disable_fog=True,options=sc.InterfaceOptions(raw=True)))
            prev={}; prev_t={};ids={};fires=[];targets=[];blasts=[]
            ctrl.step(2)
            for frame in range(2,2+8*d['steps']+1):
                ob=ctrl.observe().observation; assert ob.game_loop==frame
                units={u.tag:u for u in ob.raw_data.units if u.unit_type in (9,105,107) and u.owner in (1,2)}
                if (frame-2)%8==0 and (frame-2)//8<len(rows):
                    _,av,ev,*_=rows[(frame-2)//8]
                    for group,owner in [(av,1),(ev,2)]:
                        for k,v in group.items():
                            if k in ids:continue
                            fit=[u.tag for u in units.values() if u.owner==owner and u.unit_type==v[0] and dist([u.pos.x,u.pos.y],v[1])<.001]
                            assert len(fit)==1;ids[k]=fit[0]
                    bytag={v:k for k,v in ids.items()}
                    qs={}
                    for tag,u in units.items():
                        if u.owner==player and tag in bytag and len(u.orders) and u.orders[0].target_unit_tag in bytag:
                            qs[bytag[tag]]=bytag[u.orders[0].target_unit_tag]
                    targets.append(qs)
                for tag,u in prev.items():
                    if u.owner!=player:continue
                    now=units.get(tag);old_target=prev_t.get(tag)
                    if now is not None and now.weapon_cooldown>max(0.,u.weapon_cooldown-1)+.25:
                        fires.append([frame,bytag.get(tag,'?'),bytag.get(old_target,'?')])
                    if u.unit_type==9 and now is None:
                        # Window event only. Nearby targets' HP losses may include simultaneous teammates.
                        before=[];after=[]
                        for t,v in prev.items():
                            if v.owner!=u.owner and dist([v.pos.x,v.pos.y],[u.pos.x,u.pos.y])<3:
                                before.append([bytag.get(t,'?'),v.health]);after.append(units[t].health if t in units else 0)
                        blasts.append([frame,bytag.get(tag,'?'),before,after])
                prev_t={tag:u.orders[0].target_unit_tag for tag,u in units.items() if len(u.orders)}
                prev=units
                if frame<2+8*d['steps']:ctrl.step(1)
            sides[str(player)]={'orders':targets,'fires':fires,'banes_lost':blasts}
    put(out,dict(replay=d['replay'],sides=sides))
if __name__=='__main__':
    split,arms,n,w=sys.argv[1:];jobs=[(split,a,i) for i in range(int(n)) for a in arms.split(',')]
    with ProcessPoolExecutor(int(w)) as pp:list(pp.map(measure,jobs))
