"""Public role and target features shared by fitting and deployment."""
from math import dist
HYDRA, LING, BANE = 107,105,9
MODES = ['release','duel','pair','guard','block','clamp']
OPTIONS = [(m,4) for m in MODES]+[('release',1),('release',3)]

def describe(allies,enemies,roles,mode,duration,step):
    actor,partner,enemy = roles
    own,foe = allies[actor],enemies[enemy]
    support = [u for a,u in allies.items() if a!=actor and u[0]!=BANE]
    reach = {HYDRA:5.88,LING:1.,BANE:1.075}
    features = {
        'allies':len(allies),'enemies':len(enemies),'turn':step,
        'allied_hydra':sum(u[0]==HYDRA for u in allies.values()),
        'enemy_bane':sum(u[0]==BANE for u in enemies.values()),
        'actor_hp':own[2],'actor_cd':own[3],
        'actor_hydra':int(own[0]==HYDRA),'target_hp':foe[2],
        'target_hydra':int(foe[0]==HYDRA),'target_bane':int(foe[0]==BANE),
        'partner_present':int(partner is not None),
        'actor_gap':dist(own[1],foe[1])-reach[own[0]],
        'partner_gap':dist(allies[partner][1],foe[1])-reach[allies[partner][0]] if partner is not None else 12.,
        'other_shooters':sum(dist(u[1],foe[1])<=reach[u[0]] for u in support),
        'threats':sum(dist(v[1],own[1])<=reach[v[0]] for v in enemies.values()),
        'duration':duration,
    }
    features.update({'is_'+m:int(m==mode) for m in MODES})
    return features

def score(tree,features,mode,duration):
    while 'feature' in tree:
        tree=tree['left'] if features[tree['feature']]<=tree['threshold'] else tree['right']
    return tree['options'].get(f'{mode}/{duration}',0.)

