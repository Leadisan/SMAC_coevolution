"""Protoss trajectories calibrate target acquisition, movement, and attacks still in flight."""
from ctypes import CDLL, POINTER, c_double, c_int
import importlib.util
import math
from pathlib import Path
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('protoss_forecast',HERE/'policy.py')
forecast=importlib.util.module_from_spec(spec);spec.loader.exec_module(forecast)

class TeamPolicy(forecast.TeamPolicy):
    def __init__(self,variant):
        super().__init__('forward_model')
        self.option.mode={'impact_delay':6,'impact_block':7,'pending_fire':8}[variant]
        self.option.lib=CDLL(str(HERE/'native_physics.so'))
        self.option.lib.select_protoss.argtypes=[POINTER(c_double), POINTER(c_int), POINTER(c_int), POINTER(c_int), c_int, POINTER(c_int), POINTER(c_double)]
        self.option.lib.set_observed_shots.argtypes=[POINTER(c_int)]
        self.previous={};self.enemy_hp={}

    def act(self,payload,base_actions):
        s=payload['state'];allies=s['allies'];foes=s['visible_enemies']
        hp={e:v['effective_health'] for e,v in foes.items()}
        pending=(c_int*5)(*[-1]*5)
        for a,(cd,e) in self.previous.items():
            if not (a in allies and allies[a]['alive'] and e in foes and allies[a]['unit_type_id']!=73):
                continue
            fired=allies[a]['weapon_cooldown_loops']>max(0.,cd-8)+.02
            if fired and self.enemy_hp.get(e,0)-hp[e]<3:
                pending[int(a[1:])]=int(e[1:])+5
        self.option.lib.set_observed_shots(pending)
        commands=super().act(payload,base_actions)
        self.previous={}
        for a,u in allies.items():
            if not u['alive']:continue
            action=commands[int(a[1:])]
            if action>=6:e='e'+str(action-6)
            elif action==1:
                seen=[e for e in foes if s['relations'][a][e]['in_weapon_range']]
                e=min(seen,key=lambda e:math.dist(u['position'],foes[e]['position']),default=None)
            else:e=None
            self.previous[a]=(u['weapon_cooldown_loops'],e)
        self.enemy_hp=hp
        self.telemetry['pending']={f'u{i}':f'e{k-5}' for i,k in enumerate(pending) if k>=5}
        return commands
