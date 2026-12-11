"""Coarse legal features on the shared decision prefix, before either native branch acts."""
from public import *
NAMES={'duo_primary':'endgame_stack','duo_chain':'endgame_stack','finish_chain':'kill_chain','recover_draw':'recover_deficit','recover_burst':'recover_deficit','lure_hold':'lure_support','lure_pulse':'lure_support','cool_commit':'retaliate','cool_pulse':'retaliate','wave_press':'isolate_wave','wave_shoot':'isolate_wave','turn_focus':'enemy_turns','turn_pulse':'enemy_turns'}
GRID={'n':[2,3,4],'deficit':[-1,0,1],'giants':[0],'ranged':[2,3],'health_ratio':[.85,1.05,1.3],'exposed':[0,1,2],'ready':[0],'actor_hp':[70,130],'single':[0],'new_attack':[0],'original_attack':[0],'spread':[6],'step':[12,24,40],'nearby_helpers':[1,2]}
def features(initial,row,old,new):
    us=row['allies'];fo=row['visible_enemies'];changed=[a for a in us if old[idx(a)]!=new[idx(a)]];assert changed
    a=changed[0];u=us[a];j=idx(a);p=[v[1] for v in initial.values()]
    return dict(n=len(us),deficit=len(fo)-len(us),giants=sum(v[0]==4 for v in initial.values()),ranged=sum(v[0]==74 for v in initial.values()),health_ratio=sum(total(v) for v in fo.values())/max(1,sum(total(v) for v in us.values())),exposed=sum(gap(v,u)<=.2 for v in fo.values()),ready=int(u[4]<=8),actor_hp=total(u),single=int(len(changed)==1),new_attack=int(new[j]>=6),original_attack=int(old[j]>=6),spread=max(dist(x,y) for x in p for y in p),step=row['step'],nearby_helpers=sum(b!=a and dist(w[1],u[1])<=5 for b,w in us.items()))
def applies(rule,f):
    if isinstance(rule,bool):return rule
    return (f[rule['f']]<=rule['t'])==rule['le']
def allowed(trees,f):return sum(applies(t,f) for t in trees)>=2
def in_scope(arm,initial):
    if not arm.startswith('lure_'):return True
    team=[v[0] for v in initial.values()];p=[v[1] for v in initial.values()]
    return 4 not in team and team.count(74)>=4 and max(dist(x,y) for x in p for y in p)>6
