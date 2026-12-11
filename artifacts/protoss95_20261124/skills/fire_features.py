"""Features for native release during one SMAC decision, conditional on the actual allowed command."""
import math
RANGE={73:.1,74:6.,4:7.}
RAD={73:.5,74:.625,4:1.}
LIMIT={73:150.,74:160.,4:350.}
DIR={2:(0.,1.),3:(0.,-1.),4:(1.,0.),5:(-1.,0.)}
NAMES=['kind','stop','cd','target_gap','target_center','prev_command_same','previous_move','actor_travel','target_travel','direction_to_target','relative_gap_change','other_near_target','enemy_covered','hp_fraction','target_hp','another_enemy_closer','prev_command_dot','earlier_covered']
def gap(a,b):return math.dist(a[1],b[1])-RANGE[a[0]]-RAD[a[0]]-RAD[b[0]]
def dot(a,b):return (a[0]*b[0]+a[1]*b[1])/max(.001,math.hypot(*a)*math.hypot(*b))
def prepare(s):
    def pack(u):
        return [u['unit_type_id'],[round(v,3) for v in u['position']],round(u['health'],3),round(u['shield'],3),round(u['weapon_cooldown_loops'],3) if u.get('weapon_cooldown_loops') is not None else None]
    return {'allies':{a:pack(u) for a,u in s['allies'].items() if u['alive']},'visible_enemies':{e:[u['unit_type_id'],[round(v,3) for v in u['position']],round(u['health'],3),round(u['shield'],3),None] for e,u in s['visible_enemies'].items()}}
def features(prev,now,a,cmd):
    u=now['allies'][a];old=(prev or now)['allies'].get(a,u);vs=now['visible_enemies'];back=(prev or now)['visible_enemies']
    if not vs:return None
    closest=min(vs,key=lambda e:math.dist(u[1],vs[e][1]))
    tgt=f'e{cmd-6}' if cmd>=6 else closest
    if tgt not in vs:return None
    v=vs[tgt];ov=back.get(tgt,v);p=u[1];delta=(p[0]-old[1][0],p[1]-old[1][1]);aim=(v[1][0]-p[0],v[1][1]-p[1])
    last=prev['actions'][int(a[1:])] if prev else -1
    direction=DIR.get(last,(0.,0.))
    if last>=6 and (e:=f'e{last-6}') in back:direction=(back[e][1][0]-old[1][0],back[e][1][1]-old[1][1])
    return [{73:1,74:2,4:3}[u[0]],int(cmd==1),u[4],gap(u,v),math.dist(p,v[1]),int(last==cmd),int(last in DIR),math.hypot(*delta),math.dist(ov[1],v[1]),dot(delta,aim),gap(u,v)-gap(old,ov),
            sum(gap(w,v)<.2 for k,w in now['allies'].items() if k!=a),sum(gap(u,w)<=.02 for w in vs.values()),
            sum(u[2:4])/LIMIT[u[0]],sum(v[2:4])/LIMIT[v[0]],int(closest!=tgt),dot(direction,aim),int(gap(old,ov)<.05)]
