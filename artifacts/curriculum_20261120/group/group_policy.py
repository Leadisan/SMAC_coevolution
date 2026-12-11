"""One Protoss group engagement. The inputs are shared public units and legal actions."""
import math

RADIUS = {4: 1., 73: .5, 74: .625}
RANGE = {4: 7., 73: .1, 74: 6.}
MOVE = {2: (0, 1), 3: (0, -1), 4: (1, 0), 5: (-1, 0)}
MAX_HP = {4: 350., 73: 150., 74: 160.}
HORIZON = 5
FEATURES = ('visible_count', 'primary_hp', 'core_ready', 'front_hp_pct', 'front_cd',
            'front_threats', 'enemy_overmatch', 'distance_to_secondary', 'ranged_core')

def index(key):
    return int(key[1:])

def hp(unit):
    return unit[2]+unit[3]

def dist(a,b):
    return math.dist(a[1],b[1])

def reach(a,b):
    return RANGE[a[0]]+RADIUS[a[0]]+RADIUS[b[0]]

def hittable(row, a, e):
    allies, foes = row['allies'], row['visible_enemies']
    return (a in allies and e in foes and row['masks'][index(a)][6+index(e)]
            and dist(allies[a], foes[e]) <= reach(allies[a], foes[e])+.001)

def threats(row, a):
    return [e for e,u in row['visible_enemies'].items() if dist(u,row['allies'][a]) <= reach(u,row['allies'][a])]

def to_row(payload):
    state = payload['state']
    def slim(u):
        return [u.get(k) for k in ('unit_type_id','position','health','shield','weapon_cooldown_loops')]
    allies = {a:slim(u) for a,u in state['allies'].items() if u['alive']}
    foes = {e:slim(u) for e,u in state['visible_enemies'].items()}
    masks = [[int('u'+str(i) not in allies)]+[0]*10 for i in range(5)]
    for a in allies:
        mask=masks[index(a)]
        mask[1]=1
        for j in state['movement_candidates'][a]:
            mask[int(j)]=1
        for e,r in state['relations'][a].items():
            mask[6+index(e)]=int(r['smac_attack_available'])
    return {'step':201-state['steps_remaining'], 'allies':allies,'visible_enemies':foes,'masks':masks}

def bind(row,k):
    allies, foes = row['allies'],row['visible_enemies']
    if len(allies)!=k or not foes:
        return None
    choices=[]
    for e, enemy in foes.items():
        possible=[a for a in allies if hittable(row,a,e)]
        if len(possible)<2 or not any(allies[a][4]<=8 for a in possible):
            continue
        core=sorted(possible,key=lambda a:(allies[a][4]>8,dist(allies[a],enemy),a))[:2]
        choices.append(((hp(enemy)/len(possible),e),e,core))
    if not choices:
        return None
    _,e,core=min(choices)
    front=min(core,key=lambda a:(hp(allies[a])/MAX_HP[allies[a][0]],-len(threats(row,a)),a))
    cover=next(a for a in core if a!=front)
    # Bind one third actor and one different visible enemy. Closing / pulling
    # this enemy is a separate intervention from simply splitting a volley.
    nearby=sorted((dist(allies[a],v),a,b) for a in allies if a not in core
                  for b,v in foes.items() if b!=e)
    decoy=nearby[0][1] if nearby else None
    secondary=nearby[0][2] if nearby else None
    f={'visible_count':len(foes),'primary_hp':round(hp(foes[e]),2),'core_ready':sum(allies[a][4]<=8 for a in core),
       'front_hp_pct':round(100*hp(allies[front])/MAX_HP[allies[front][0]],2),'front_cd':allies[front][4],
       'front_threats':len(threats(row,front)),'enemy_overmatch':len(foes)-k,'distance_to_secondary':round(nearby[0][0],2) if nearby else 100.,
       'ranged_core':sum(allies[a][0]!=73 for a in core)}
    return {'step':row['step'],'members':sorted(allies),'core':core,'primary':e,'front':front,'cover':cover,
            'decoy':decoy,'secondary':secondary,'features':f}

def endpoint(unit, act):
    amount=1.4765625 if unit[0]==74 else 1.125
    return [unit[1][i]+amount*MOVE[act][i] for i in (0,1)]

def retreat(row, a, threat, core=()):
    unit=row['allies'][a]; foes=row['visible_enemies']
    def score(point):
        # Exposure (reachable visible enemies) first, then enemy reach margin.
        margins=[math.dist(point,v[1])-reach(v,unit) for v in foes.values()]
        return (-sum(d<=0 for d in margins),min(margins),
                math.dist(point,foes[threat][1]),sum(math.dist(point,row['allies'][b][1]) for b in core if b in row['allies']))
    options=[(score(endpoint(unit,j)),j) for j in MOVE if row['masks'][index(a)][j]]
    if options:
        value,act=max(options)
        if value>score(unit[1]):
            return act
    return None

def select(tree, features):
    if isinstance(tree,str):
        return tree
    return select(tree['left'] if features[tree['feature']]<=tree['threshold'] else tree['right'],features)

class GroupSkill:
    """Fresh instance per game. Each tested cardinality can be entered once."""
    def __init__(self,k,tree='base'):
        self.k=k; self.tree=tree; self.binding=None; self.skipped=False; self.arm=None
        self.ended=None; self.turns=0; self.events=[]; self.pulled=False
    def act_row(self,row,original):
        out=original.copy()
        if self.ended or self.skipped:
            return out
        if self.binding is None:
            self.binding=bind(row,self.k)
            if self.binding is None:
                return out
            self.arm=select(self.tree,self.binding['features'])
        b=self.binding; e=b['primary']; allies=row['allies']; foes=row['visible_enemies']
        if self.turns>=HORIZON or e not in foes or any(a not in allies for a in b['core']):
            self.ended='time' if self.turns>=HORIZON else ('primary_absent' if e not in foes else 'core_dead')
            return out
        self.turns+=1
        focus_members=b['members'] if self.arm=='focus' else b['core']
        if self.arm!='base':
            for a in focus_members:
                if hittable(row,a,e):
                    out[index(a)]=6+index(e)
        a=b['front']; cover=b['cover']; move=None; role=None
        if self.arm=='relay' and hittable(row,cover,e) and threats(row,a):
            # Cover actually retains the attack order. Once the front gets a legal
            # ready shot it rejoins. No forced sacrifice of a ready volley.
            if allies[a][4]>8:
                move=retreat(row,a,min(threats(row,a),key=lambda key:dist(allies[a],foes[key])))
                role='cover_move'
        if self.arm=='draw' and b['decoy'] in allies and b['secondary'] in foes:
            a=b['decoy']; other=b['secondary']; unit=allies[a]; target=foes[other]
            gap=dist(unit,target)
            if gap<=reach(target,unit)+1:
                self.pulled=True
            if self.pulled:
                move=retreat(row,a,other,b['core'])
                role='draw_away'
            elif gap<=9:
                opts=[(math.dist(endpoint(unit,j),target[1]),j) for j in MOVE if row['masks'][index(a)][j]]
                if opts and min(opts)[0]<gap-.15:
                    move=min(opts)[1]; role='draw_contact'
        if move is not None:
            out[index(a)]=move
        self.events.append({'step':row['step'],'arm':self.arm,'role':role if move is not None else None,
                            'mover':a if move is not None else None,'original':original,'orders':out.copy(),
                            'visible_enemy_range':{m:len(threats(row,m)) for m in b['members'] if m in allies},
                            'ready_primary':[m for m in b['members'] if hittable(row,m,e) and allies[m][4]<=8]})
        return out
    def act(self,payload,orders):
        return self.act_row(to_row(payload),orders)
