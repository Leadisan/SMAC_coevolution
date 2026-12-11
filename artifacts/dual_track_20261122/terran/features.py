"""Shared decision-time features from current public units, masks and proposed commands."""
import math

def action_target(command):
    return f"e{command-6}" if command>=6 else None

def compact(state):
    def units(group, own):
        return {k:[u["unit_type_id"],u["position"],u["health"],u["weapon_cooldown_loops"] if own else None]
                for k,u in group.items() if u["alive"]}
    mask = [[False]*11 for _ in range(5)]
    allies = units(state["allies"],True)
    enemies = units(state["visible_enemies"],False)
    for a,u in allies.items():
        if u[0]!=54:
            for e in enemies:
                mask[int(a[1:])][6+int(e[1:])] = state["relations"][a][e]["smac_attack_available"]
    return dict(allies=allies,enemies=enemies,masks=mask)

def damage(u,v):
    return (6-int(v[0]==51)) if u[0]==48 else (19 if v[0]==51 else 10)

def maxhp(u):
    return {48:45,51:125,54:150}[u[0]]

def in_range(u,v):
    radius={48:.375,51:.5625,54:.75}
    return math.dist(u[1],v[1]) <= (5 if u[0]==48 else 6)+radius[u[0]]+radius[v[0]]

def features(f,base,new):
    own=f["allies"]; enemy=f["enemies"]
    i=next(i for i,(a,b) in enumerate(zip(base,new)) if a!=b)
    a=f"u{i}"; t=action_target(new[i]); old=action_target(base[i])
    u=own[a]; v=enemy[t]; original=enemy[old]
    ground={b:w for b,w in own.items() if w[0]!=54}
    supporters=[b for b,w in ground.items() if b!=a and action_target(base[int(b[1:])])==t]
    return dict(healer=int(any(w[0]==54 for w in own.values())), guns=len(ground),
                marauder=int(u[0]==51), hp=u[2]/maxhp(u), cooldown=u[3],
                target_is_armored=int(v[0]==51), target_hp=v[2]/maxhp(v),
                relative_hits=v[2]/damage(u,v)-original[2]/damage(u,original),
                allies_on_target=len(supporters),
                ready_support=sum(ground[b][3]<=8 for b in supporters),
                target_threats=sum(in_range(v,w) for w in ground.values()),
                actor_threats=sum(in_range(w,u) for w in enemy.values() if w[0]!=54),
                target_distance=math.dist(u[1],v[1]), old_distance=math.dist(u[1],original[1]),
                changed_actors=sum(a!=b for a,b in zip(base,new)))

def proposed_relay(f,old_actions,prev,guard):
    if prev is None:
        return None
    own=f["allies"]; foes=f["enemies"]; eligible=[]
    for b,gun in own.items():
        before=prev["allies"].get(b); j=int(b[1:])
        if gun[0]==54 or before is None:continue
        e=action_target(prev["actions"][j])
        if e not in foes or foes[e][0]==54 or e not in prev["enemies"]:continue
        if gun[3]<=max(0,before[3]-8)+.5 or gun[3]<=8:continue
        v=foes[e]
        others=[a for a,u in own.items() if a!=b and u[0]!=54 and u[3]<=8]
        counted=sum(damage(own[a],v) for a in others if action_target(old_actions[int(a[1:])])==e)
        if counted>=v[2] or guard and counted:continue
        for a in others:
            i=int(a[1:]);u=own[a];origin=action_target(old_actions[i])
            if origin==e or not f["masks"][i][6+int(e[1:])] or not in_range(u,v):continue
            if origin in foes and foes[origin][2]<=damage(u,foes[origin]):continue
            if old_actions[i] in (2,3,4,5) and u[2]/maxhp(u)<.65:continue
            need=(v[2]-counted)/damage(u,v)
            if guard and (need>2 or origin in foes and foes[origin][2]/damage(u,foes[origin])<=need):continue
            if need>4:continue
            eligible.append((need,math.dist(u[1],v[1]),a,b,e))
    if not eligible:return None
    _,_,actor,partner,target=min(eligible)
    return actor,partner,target
