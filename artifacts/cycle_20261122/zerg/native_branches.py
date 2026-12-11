"""Development only: verify native checkpoint and the exact original continuation for EACH training prefix."""
from cycle import *
from hands import choices,joint_features
from s2clientprotocol import sc2api_pb2 as sc
from absl import flags
import random,copy,gzip,math
from forecast import Policy
from data import trace
import numpy as np
MUTABLE='_episode_count _episode_steps _total_steps _obs agents enemies previous_ally_units previous_enemy_units death_tracker_ally death_tracker_enemy last_action last_submissions last_action_results reward battles_game battles_won win_counted defeat_counted timeouts last_stats'.split()
def raw(ctrl):
 return sorted((u.tag,u.unit_type,u.owner,u.health,u.weapon_cooldown,u.pos.x,u.pos.y,u.facing,tuple((r.ability_id,r.target_unit_tag,r.target_world_space_pos.x,r.target_world_space_pos.y) for r in u.orders)) for u in ctrl.observe().observation.raw_data.units if u.owner in (1,2))
def sig(x):return hashlib.sha256(repr(x).encode()).hexdigest()
def savepv(v):return {k:copy.deepcopy(v.env.__dict__[k]) for k in MUTABLE if k in v.env.__dict__}
def restore(v,store):
 v._controller._client.send(quick_load=sc.RequestQuickLoad())
 for k,x in store.items():setattr(v.env,k,copy.deepcopy(x))
 v.env._obs=v._controller.observe()
def observe(v,data,mem):
 actor,t,hp,old,sh,feedback=mem
 s=env.build_request(v,data,'local',0,hp,old,sh,feedback)['state'];s['game_loop']=2+t*8
 return s
def fire(v,mem,s,act):
 actor,t,hp,old,sh,feedback=mem;loop=v._obs.observation.game_loop
 assert all(mask[k] for mask,k in zip(v.get_avail_actions(),act))
 nh={u.tag:u.health for u in v.agents.values()};ns={u.tag:u.shield for u in v.agents.values()}
 _,end,info=v.step(act);nmem=(actor,t+1,nh,{f'u{i}':str(a) for i,a in enumerate(act)},ns,env.action_feedback(v,loop))
 return nmem,end,info
def mt(v):return sum(u.health for u in v.agents.values())-sum(vv.health for vv in v.enemies.values())
def state_id(v):
 return sig(sorted((u.tag,u.unit_type,u.owner,u.health,u.weapon_cooldown,u.pos.x,u.pos.y,u.facing,tuple((r.ability_id,r.target_unit_tag,r.target_world_space_pos.x,r.target_world_space_pos.y) for r in u.orders)) for u in v._obs.observation.raw_data.units if u.owner in (1,2)))
def continuation(v,data,mem,first=None,initial=None,window=48,history=False):
 diff=mt(v);events=[];brief=[];out='censored';net4=net8=None;steps=0
 for k in range(window):
    s=observe(v,data,mem);outact,_=mem[0].act(s,None)
    if k==0 and first is not None:outact=first
    if history:events.append([state_id(v),outact])
    if k<8:
        slim=lambda u:[u['unit_type_id'],u['position'],u['health'],u.get('weapon_cooldown_loops')]
        brief.append([mem[1],{a:slim(u) for a,u in s['allies'].items() if u['alive']},{e:slim(w) for e,w in s['visible_enemies'].items()},outact])
    mem,done,info=fire(v,mem,s,outact);steps=k+1
    if steps==4 or done and net4 is None:net4=mt(v)-diff
    if steps==8 or done and net8 is None:net8=mt(v)-diff
    if done:out=env.outcome(info,v);break
 if history:events.append([state_id(v),None])
 return dict(out=out,steps=steps,brief=brief,h4=net4,h8=net8,terminal_delta=mt(v)-diff,history=sig(events) if history else None)
def process(task,force_fresh=False):
 s,idx,t,nmax=task;path=HOME/'branches'/s/f'{idx:03d}'/f'{t:03d}.json'
 if path.exists():
  prev=env.read(path)
  if prev.get("exact_suffix") or prev.get("acquired")=="fresh_native":return
 if not flags.FLAGS.is_parsed():flags.FLAGS(['branch'])
 m=env.read(HOME/(s+'.json'));ep=m['episodes'][idx];cfg=copy.deepcopy(m['env_args']);cfg['seed']=ep['sc2_seed'];random.seed(cfg['seed']);np.random.seed(cfg['seed'])
 v=env.ReplayableEnv(cfg)
 try:
  v.reset_record(ep);v.env.scenario_brief=env.public_brief(cfg);d=v._controller.data();assert env.audit_unit_balance(v,d)['passed']
  tr=trace(s,'forecast',idx);mem=(Policy('forecast'),0,{}, {},{},None)
  for k in range(t):
    state=observe(v,d,mem);aa,_=mem[0].act(state,None);assert aa==tr[k][3],('prefix drift',k)
    mem,done,info=fire(v,mem,state,aa);assert not done
  raw0=raw(v._controller);sav=savepv(v);sm=copy.deepcopy(mem);ss=observe(v,d,copy.deepcopy(mem));base,_=copy.deepcopy(mem[0]).act(ss,None);assert base==tr[t][3]
  options=choices(ss,base,t+1)
  if len(options)>nmax:
    rng=random.Random(ep['sc2_seed']*73+t)
    joint=[p for p in options if sum(a!=b for a,b in zip(p[1],base))>1]
    singles=[p for p in options if p not in joint];rng.shuffle(singles);rng.shuffle(joint);opts=joint[:min(3,nmax//2)]+singles[:max(0,nmax-min(3,len(joint)))]
    options=opts[:nmax]
  v._controller._client.send(quick_save=sc.RequestQuickSave())
  ref=continuation(v,d,copy.deepcopy(sm),history=True);restore(v,sav);same=raw(v._controller)==raw0
  check=continuation(v,d,copy.deepcopy(sm),history=True);valid=same and ref==check and not force_fresh
  rec=dict(seed=ep['sc2_seed'],idx=idx,t=t,reference=ref,restore_controls=check,exact_prefix=same,exact_suffix=valid,n_alive=len(tr[t][1]),original=base,options=[])
  if valid:
    for name,act in options:
        restore(v,sav);assert raw(v._controller)==raw0
        outcome=continuation(v,d,copy.deepcopy(sm),first=act,history=False)
        rec['options'].append(dict(option=name,a=act,f=joint_features(ss,base,act,t+1),v=outcome))
    rec['acquired']='verified_quickload'
  else:
    v.close();v=None
    def fresh(override,keep_history):
        w=env.ReplayableEnv(copy.deepcopy(cfg))
        try:
            random.seed(cfg['seed']);np.random.seed(cfg['seed']);w.reset_record(ep);w.env.scenario_brief=env.public_brief(cfg);dd=w._controller.data();mm=(Policy('forecast'),0,{},{},{},None)
            for iii in range(t):
                sss=observe(w,dd,mm);aa,_=mm[0].act(sss,None);assert aa==tr[iii][3];mm,end,_=fire(w,mm,sss,aa);assert not end
            assert raw(w._controller)==raw0,('fresh_native_prefix',s,idx,t)
            return continuation(w,dd,mm,first=override,history=keep_history)
        finally:w.close()
    fresh_ref=fresh(None,True);assert fresh_ref==ref,('fresh_suffix',s,idx,t)
    rec['acquired']='fresh_native'
    for name,act in options[:min(4,len(options))]:
        rec['options'].append(dict(option=name,a=act,f=joint_features(ss,base,act,t+1),v=fresh(act,False)))
  path.parent.mkdir(exist_ok=True,parents=True);put(path,rec)
 finally:
  if v is not None:v.close()
def wrapped(task):
 # Route through one native slot for the full batch, released before the next prefix.
 import zlib
 ix,t=task[1:3];j=zlib.crc32(f'branch:{ix}:{t}'.encode())%15
 with (HOME/'slots'/str(j)).open('a') as f:
    fcntl.flock(f,fcntl.LOCK_EX);process(task)
def pick(s,idx,n,nmax):
 rows=trace(s,'forecast',idx);out=[];rng=random.Random(idx*107+29);used=set()
 for group in (1,2,3,4,5):
    available=[r[0] for r in rows if len(r[1])==group and r[2] and r[0]<len(rows)-1 and (min(math.dist(v[1],e[1]) for v in r[1].values() for e in r[2].values())<7.5)]
    if available:
      t=rng.choice(available);out.append((s,idx,t,nmax));used.add(t)
 for t in [r[0] for r in rows if r[2] and r[0] not in used][:n]:out.append((s,idx,t,nmax))
 return out[:n]
if __name__=='__main__':
 s,start,end,n,nmax,nw=sys.argv[1:];jobs=[j for i in range(int(start),int(end)) for j in pick(s,i,int(n),int(nmax))]
 with ProcessPoolExecutor(int(nw)) as ex:list(ex.map(wrapped,jobs))
