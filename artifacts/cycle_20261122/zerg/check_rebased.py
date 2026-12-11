from cycle import *
from s2clientprotocol import sc2api_pb2 as sc
from absl import flags
import copy
def state(ctrl):
 o=ctrl.observe().observation
 return o.game_loop,[(u.tag,u.unit_type,u.owner,u.health,u.weapon_cooldown,u.pos.x,u.pos.y,u.facing,tuple((r.ability_id,r.target_unit_tag,r.target_world_space_pos.x,r.target_world_space_pos.y) for r in u.orders)) for u in o.raw_data.units if u.owner in (1,2)]
def test():
 if not flags.FLAGS.is_parsed():flags.FLAGS(['probe'])
 m=env.read(HOME/'train.json');x=m['episodes'][0];cfg=copy.deepcopy(m['env_args']);cfg['seed']=x['sc2_seed'];v=env.ReplayableEnv(cfg)
 try:
  v.reset_record(x);ctrl=v._controller
  for t in range(4):v.step([1]*5)
  initial=state(ctrl);print('keys',sorted(v.env.__dict__),flush=True)
  try:
   saved=ctrl._client.send(quick_save=sc.RequestQuickSave());print('save',repr(saved),flush=True)
   ctrl.step(16);after=state(ctrl);loaded=ctrl._client.send(quick_load=sc.RequestQuickLoad());now=state(ctrl);print('loaded',repr(loaded),initial[0],now[0],len(initial[1]),len(now[1]),'same_units',initial[1]==now[1],initial[1][:2],now[1][:2],flush=True)
   ctrl.step(16);again=state(ctrl);print('same',after[0],again[0],after==again);return dict(save_state_exact=initial==now,units_exact=initial[1]==now[1],next_units_exact=after[1]==again[1],n_units=[len(initial[1]),len(now[1]),len(after[1]),len(again[1])],twice_suffix_exact=after==again,before=initial[0],restored=now[0])
  except Exception as err:return dict(error=repr(err))
 finally:v.close()
while True:
 used=False
 for j in range(15):
  with (HOME/'slots'/str(j)).open('a') as f:
   try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:continue
   d=test();put(HOME/'restore_rebased.json',d);used=True;break
 if used:break
 time.sleep(.25)
