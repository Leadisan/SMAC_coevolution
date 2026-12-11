"""Offline order readback. Only training replay files are accepted; never imported by a game policy."""
import os,json,gzip,hashlib,sys,tempfile,time
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from absl import flags
from pysc2 import run_configs
from s2clientprotocol import sc2api_pb2 as sc
HERE=Path(__file__).resolve().parent;H=HERE.parent;ROOT=H.parents[1];G=H/'trials/games'
sys.path.insert(0,str(ROOT/'artifacts/opponent_skill_audit_20261120/opponent'));from observe import MAP,align,KINDS
def read(p):return json.loads(p.read_text())
def dest(s,a,i):return HERE/'bonds'/s/a/(i+'.json')
def joblist():
    arms=('lock_sensitive','lock_frozen','lock_stable','acquire_once','acquire_pair','acquire_cover')
    requests={}
    for stage in sorted(G.glob('train*')):
        for arm in arms:
            for marker in sorted((stage/arm).glob('*/complete.json')):
                i=marker.parent.name;other=stage/'shot_history_safe'/i/'complete.json'
                if not other.is_file():continue
                for a,m in [(arm,marker),('shot_history_safe',other)]:
                    p=m.parent/str(read(m)['attempt']);requests[(stage.name,a,i)]=p
    return requests
def firstrow(p):
    with gzip.open(p/'trace.jsonl.gz','rt') as fd:return json.loads(fd.readline())
def readback(ctrl,p):
    f=firstrow(p);v=read(p/'result.json');seed=v['episode']['sc2_seed']
    data=(p/'episode.SC2Replay').read_bytes();assert hashlib.sha256(data).hexdigest()==v['episode']['replay_sha256']
    player=2;ctrl.start_replay(sc.RequestStartReplay(replay_data=data,map_data=MAP.read_bytes(),observed_player_id=player,disable_fog=True,options=sc.InterfaceOptions(raw=True)))
    ctrl.step(2);ours={};foes={};opponents={};assigned={};first_fire={};last_cd={};last_order={};initial=None
    for loop in range(2,34):
        state=ctrl.observe().observation;assert state.game_loop==loop
        units=[u for u in state.raw_data.units if u.unit_type in KINDS];us={u.tag:u for u in units if u.owner==1};vs={u.tag:u for u in units if u.owner==2}
        if loop==2:
            align(list(us.values()),f['allies'],ours);align(list(vs.values()),f['visible_enemies'],foes)
            opponents={tag:e for e,tag in foes.items()};ident={tag:a for a,tag in ours.items()}
            for tag,u in vs.items():
                if tag not in opponents:opponents[tag]='hidden_%d_%.3f_%.3f'%(u.unit_type,u.pos.x,u.pos.y)
            assert len(set(opponents.values()))==5
            initial=sorted((opponents[tag],u.unit_type,round(u.pos.x,3),round(u.pos.y,3)) for tag,u in vs.items())
        for tag,u in vs.items():
            e=opponents[tag];order=u.orders[0] if u.orders else None
            target=ident.get(order.target_unit_tag) if order and order.ability_id in (23,3674) else None
            if target and e not in assigned:assigned[e]=[target,loop]
            if tag in last_cd and u.weapon_cooldown>max(0.,last_cd[tag]-1)+.25 and e not in first_fire:
                first_fire[e]=[target if target and target==last_order.get(tag) else None,loop]
            last_cd[tag]=u.weapon_cooldown;last_order[tag]=target
        if loop<33:ctrl.step(1)
    return dict(seed=seed,scenario=v['episode']['scenario_sha256'],outcome=v['episode']['outcome'],public_first=f['actions'],native_first_assignment=assigned,native_first_release=first_fire,geometry=initial)
def work(items):
    os.environ['SC2PATH']=str(ROOT/'StarCraftII')
    if not flags.FLAGS.is_parsed():flags.FLAGS(['development-readback'])
    with run_configs.get(version='4.10.0').start(want_rgb=False) as ctrl:
        for (s,a,i),p in items:
            q=dest(s,a,i);q.parent.mkdir(parents=True,exist_ok=True)
            doc=readback(ctrl,p)
            with tempfile.NamedTemporaryFile(dir=q.parent,mode='w',delete=False) as tmp:json.dump(doc,tmp);tmpname=tmp.name
            os.replace(tmpname,q)
def main():
    tasks=joblist();todo=[]
    for key,p in tasks.items():
        s,a,i=key;q=dest(s,a,i)
        if q.exists():continue
        if a!='shot_history_safe':
            ref=tasks[(s,'shot_history_safe',i)]
            if firstrow(p)['actions']==firstrow(ref)['actions']:
                assert read(p/'result.json')['episode']['outcome']==read(ref/'result.json')['episode']['outcome']
                continue
        todo.append((key,p))
    with ProcessPoolExecutor(3) as pool:list(pool.map(work,[todo[j:j+6] for j in range(0,len(todo),6)]))
    summary={};rows=[]
    for (s,a,i),p in tasks.items():
        if a=='shot_history_safe':continue
        ref=dest(s,'shot_history_safe',i)
        if not ref.exists():continue
        old=read(ref);q=dest(s,a,i);new=read(q) if q.exists() else old
        assert old['scenario']==new['scenario'] and old['geometry']==new['geometry']
        first=old['native_first_assignment'];second=new['native_first_assignment']
        changed=[e for e in set(first)&set(second) if first[e][0]!=second[e][0]]
        def concentration(t):return max(Counter(x[0] for x in t.values()).values(),default=0)
        entry=summary.setdefault(a,Counter());entry.update(dict(n=1,
             issued_different=int(old['public_first']!=new['public_first']),changed_enemy_assignment=int(bool(changed)),
             peak_reduced=int(concentration(second)<concentration(first)),peak_increased=int(concentration(second)>concentration(first)),
             baseline_win=old['outcome']=='win',wins=new['outcome']=='win',
             rescue=old['outcome']!='win' and new['outcome']=='win',cost=old['outcome']=='win' and new['outcome']!='win'))
        rows.append(dict(split=s,game=i,arm=a,seed=old['seed'],changed_targets=changed,old=old['outcome'],new=new['outcome'],before=first,after=second))
    (HERE/'order_readback.json').write_text(json.dumps(dict(summary=summary,rows=rows),indent=1));print(summary)
if __name__=='__main__':main()
