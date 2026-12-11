"""Fit a shallow decision gate by paired terminal wins on a single real intervention."""
from pathlib import Path
from assess import HERE,game
from experiment import native
from handoff_features import geometry,accept
import json,math
SPEC={'step':[5,10,20],'members':[3,4],'visible':[2,4],'own_cd':[8,16],'hp':[80,140],'gap':[0,1.3,3.0],'formation_gap':[6.,12.],'direct_improvement':[-.2,.2],'clearance_improvement':[0.,.7],'partner_support':[0,1],'original_move':[.5],'available_shot':[.5]}
ARMS=['one_openlane','one_unblock','one_fan']
def gather(split,arm):
    out=[];m=native.read(native.manifest(split))
    for i,ep in enumerate(m['episodes'],1):
        team=ep['episode_config']['team_gen']['ally_team']
        if team.count('stalker')<3 or 'colossus' in team:continue
        ab=game(split,arm,i,True);bb=game(split,'four_unit',i,True)
        if ab is None or bb is None:raise RuntimeError(('missing',split,arm,i))
        (ce,c),(be,b)=ab,bb
        for x,y in zip(c,b):
            assert x['before']==y['before']
            if x['actions']!=y['actions']:
                ids=[j for j in range(5) if x['actions'][j]!=y['actions'][j]];assert len(ids)==1
                j=ids[0];f=geometry(y,'u'+str(j),y['actions'][j],x['actions'][j]);break
        else:
            assert len(c)==len(b) and ce['outcome']==be['outcome'];f=None
        out.append(dict(scene=i,features=f,base=be['outcome'],branch=ce['outcome']))
    return out

def score(rows,rule):
    active=[r for r in rows if r['features'] and accept(rule,r['features'])]
    g=sum(r['branch']=='win' and r['base']!='win' for r in active);l=sum(r['branch']!='win' and r['base']=='win' for r in active)
    return {'active':len(active),'gains':g,'losses':l,'net':g-l}

def run():
    by_arm={arm:{s:gather(s,arm) for s in ('D','V')} for arm in ARMS};models=[True]+[{'feature':f,'threshold':v,'le':le} for f,vs in SPEC.items() for v in vs for le in (False,True)]
    candidates=[]
    for rank,arm in enumerate(ARMS):
        for rule in models:
            d,v=[score(by_arm[arm][s],rule) for s in ('D','V')]
            if min(d['active'],v['active'])<4 or min(d['net'],v['net'])<0:continue
            n=d['gains']+v['gains']+d['losses']+v['losses'];w=d['net']+v['net']-.8*math.sqrt(n)-.5*(rule is not True)
            candidates.append((w,min(d['net'],v['net']),-rank,d['active']+v['active'],arm,rule,d,v))
    best=max(candidates,key=lambda z:z[:4]) if candidates else None
    selection= {'arm':best[4],'rule':best[5],'D':best[6],'V':best[7],'penalized_score':best[0]} if best and best[0]>0 else {'arm':None,'rule':False}
    out={'selection':selection,'legal_features':SPEC,'arms':ARMS,'scenes':by_arm,'target':'One actual actor at one agreed state, terminal native win minus four-unit. Penalize tiny effects and require nonnegative paired net in both development panels; confirm independently.'}
    native.write(HERE/'handoff_model.json',out);print(selection)
if __name__=='__main__':run()
