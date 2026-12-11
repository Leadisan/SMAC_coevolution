"""Offline only. Recover actual enemy player orders and shooting from native replay."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import os,sys,json,math,collections
from summary import P,gettrace,rows
os.environ['TMPDIR']=str(P/'tmp');os.environ['SC2PATH']=str(P.parents[2]/'StarCraftII')
from absl import flags
from pysc2 import run_configs
from s2clientprotocol import sc2api_pb2 as sc
def play(ctrl,s,arm,i):
    rows_=gettrace(s,arm,i);folder=P/'games'/s/arm/f'{i:03}'
    replay=folder/'episode.SC2Replay';mapf=P.parents[2]/'smacv2/smacv2/env/starcraft2/maps/SMAC_Maps/32x32_flat.SC2Map'
    ctrl.start_replay(sc.RequestStartReplay(replay_data=replay.read_bytes(),map_data=mapf.read_bytes(),observed_player_id=2,disable_fog=True,options=sc.InterfaceOptions(raw=True,score=False)))
    ctrl.step(2);allies={};enemies={};snap=[];cd={}
    for t,row in enumerate(rows_):
        o=ctrl.observe().observation; assert o.game_loop==2+t*8
        us=[u for u in o.raw_data.units if u.unit_type in (48,51,54)]
        for who,record,mapping in [(1,'allies',allies),(2,'enemies',enemies)]:
            for k,u in row[record].items():
                if k not in mapping:
                    hits=[x.tag for x in us if x.owner==who and x.unit_type==u[0] and math.dist([x.pos.x,x.pos.y],u[1])<.003];assert len(hits)==1
                    mapping[k]=hits[0]
        rev={v:k for k,v in allies.items()};re={v:k for k,v in enemies.items()}
        sel={}; fired=[]
        for x in us:
            if x.owner!=2:continue
            if x.tag in cd and x.weapon_cooldown>max(0,cd[x.tag]-8)+.4:fired.append(re.get(x.tag,'unseen'))
            cd[x.tag]=x.weapon_cooldown
            if x.orders and x.orders[0].ability_id in (23,3674):sel[re.get(x.tag,'unknown'+str(x.tag))]=rev.get(x.orders[0].target_unit_tag,'unknown')
        snap.append(dict(step=t+1,targets=sel,fire=fired))
        if t+1<len(rows_):ctrl.step(8)
    return snap
def batch(job):
    s,arm,ids=job
    if not flags.FLAGS.is_parsed():flags.FLAGS(['replay'])
    with run_configs.get(version='4.10.0').start(want_rgb=False) as ctrl:
        for i in ids:
            out=P/'offline'/s/arm/f'{i:03}.json';out.parent.mkdir(exist_ok=True,parents=True)
            if not out.exists():out.write_text(json.dumps(play(ctrl,s,arm,i),separators=(',',':')))
if __name__=='__main__':
 s,a,n,w=sys.argv[1:];w=int(w);ids=list(range(1,int(n)+1));jobs=[(s,a,ids[i::w]) for i in range(w)]
 with ProcessPoolExecutor(w) as pool:list(pool.map(batch,jobs))
