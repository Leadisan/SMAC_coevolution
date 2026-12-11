"""Separate, asymmetric native SC2 1v1 mechanic calibration; no general 5v5 inference."""
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import os
import random
import sys
from run_solo import HERE,ROOT,HIST,read,write,sha
from contact_v2 import ContactV2

STAGE='drill'
sys.path.insert(0,str(ROOT/'SMAC_skills/sc2_skill_adapter'))


def prepare():
    rng=random.Random(140750000)
    args=read(HIST/'manifests/D1.json')['env_args']
    args['capability_config'].update(n_units=1,n_enemies=1)
    episodes=[]
    for i in range(32):
        # Four prespecified spacing bands and randomized angle / center, same across the arms.
        band=i%4; distance=(1.75,3.,4.5,6.)[band]+rng.uniform(-.2,.2)
        angle=rng.uniform(0,2*math.pi);cx=rng.uniform(8,24);cy=rng.uniform(8,24)
        dx,dy=math.cos(angle)*distance/2,math.sin(angle)*distance/2
        config=dict(team_gen=dict(ally_team=['stalker'],enemy_team=['zealot'],id=0),
          ally_start_positions=dict(item=[[cx-dx,cy-dy]],id=0),enemy_start_positions=dict(item=[[cx+dx,cy+dy]],id=0))
        episodes.append(dict(sc2_seed=140750000+i,index=i,episode_config=config))
    write(HERE/'drill.json',dict(env_args=args,episodes=episodes,plan='32 native asymmetric 1v1 worlds, full starting health, four distance bands. All run both frozen modes. Do not pool with naturally reached 5v5 endings. The five-member validation wrapper checks n in {5,10}; call its native RecordedEnv class directly at n=1, retaining map, movement, sight, masks, difficulty and true unit balance.'))
    print('prepared 32 independent controlled starts')


def execute(task):
    from bridge.environment import RecordedEnv
    from bridge.scenarios import reset_config
    from bridge.runner import outcome,initial_state_digest
    from bridge.policy import build_request
    from absl import flags
    if not flags.FLAGS.is_parsed():flags.FLAGS(['drill'])
    i,arm=task;folder=HERE/f'games/drill/{i:03}/{arm}';folder.mkdir(parents=True,exist_ok=True)
    if (folder/'result.json').is_file():return
    setup=read(HERE/'drill.json');sc=setup['episodes'][i];args=setup['env_args'];args['seed']=sc['sc2_seed']
    for key in ('team_gen','start_positions'):
        args['capability_config'][key].update(n_units=1,n_enemies=1,env_key=key)
    os.environ['SC2PATH']=str(ROOT/'StarCraftII')
    env=RecordedEnv(**args);skill=ContactV2({'*':arm})
    windows=[];prefix=hashlib.sha256();first_change=None;changes=0
    try:
        env.reset(reset_config(sc))
        assert env.n_agents==env.n_enemies==1
        u=env.agents[0];e=env.enemies[0]
        assert (u.unit_type,e.unit_type,u.health_max,u.shield_max,e.health_max,e.shield_max)==(74,73,80,80,100,50)
        init=initial_state_digest(env);static=env._controller.data()
        def hp():return [round(float(v.health+v.shield) if v.health>0 else 0,3) for v in (env.agents[0],env.enemies[0])]
        for t in range(1,201):
            view=build_request(env,static,'local',1)
            assert view['state']['visible_enemies'] or t>1
            before=hp();cool=env.agents[0].weapon_cooldown
            # The same shared approach-or-attack executor is used until the cooldown retreat candidate branches.
            neutral=ContactV2({'*':'shoot'}).act(view,[1])
            orders=skill.act(view,neutral);entry=skill.observation;mask=env.get_avail_agent_actions(0)
            assert mask[orders[0]]
            if t==1:prefix.update(json.dumps([before,neutral,list(mask)],default=int).encode())
            if orders!=neutral:
                if first_change is None:first_change=t
                changes+=1
            _,done,info=env.step(orders)
            after=hp()
            own_shot=int(after[0]>0 and env.agents[0].weapon_cooldown>max(0,cool-8)+.25)
            windows.append(dict(t=t,obs=entry,hp0=before,hp1=after,shots=[own_shot,None],
                   actual_living=[int(v>0) for v in before],orders=orders))
            if done:break
        assert done
        replay=folder/'episode.SC2Replay';replay.write_bytes(env._controller.save_replay())
        write(folder/'result.json',dict(stage='drill',index=i,mode=arm,seed=sc['sc2_seed'],initial=init,
          prefix=prefix.hexdigest(),memory=None,start=1,first_change=first_change,changed=changes,
          steps=t,outcome=outcome(info,env),replay=sha(replay),windows=windows))
    finally:
        env.close()


if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    else:
        jobs=[(i,m) for i in range(int(sys.argv[2])) for m in ('shoot','space3.5')]
        with ProcessPoolExecutor(max_workers=int(sys.argv[3])) as pool:list(pool.map(execute,jobs))
        print('completed',len(jobs),flush=True)
