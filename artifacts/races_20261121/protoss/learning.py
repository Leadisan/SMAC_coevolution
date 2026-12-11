"""One frozen feature split for the Stalker opening specialists, conditional controls."""
from pathlib import Path
import sys,json,math
from collections import Counter
from experiment import HERE,native
from assess import game

def feat(ep):
 team=ep['episode_config']['team_gen']['ally_team'];points=ep['episode_config']['ally_start_positions']['item']
 return {'stalkers':team.count('stalker'),'colossi':team.count('colossus'),'compact':max(math.dist(u,v) for u in points for v in points)<=6,'spread':max(math.dist(u,v) for u in points for v in points)}
def g(s,i,arm):
 a=game(s,arm,i);return a and int(a['outcome']=='win')
EARLY={'st_conserve','st_free','st_antiblob','st_swarm'}
def gather(s,arms):
 m=native.read(native.manifest(s));z=[]
 for i,ep in enumerate(m['episodes'],1):
  f=feat(ep)
  if f['stalkers']<3 or f['colossi']:continue
  base=g(s,i,'four_unit'); row={'four_unit':base}
  if base is None:return None
  for a in arms:
   if a=='four_unit':continue
   value=base if a in EARLY and f['stalkers']<4 else g(s,i,a)
   if value is None:return None
   row[a]=value
  z.append((f,row,i))
 return z
def evaluate(rows,tree):
 def arm(r):return tree if isinstance(tree,str) else tree['yes'] if r[tree['feature']]<=tree['threshold'] else tree['no']
 return sum(z[arm(f)] for f,z,i in rows),sum(z['four_unit'] for f,z,i in rows)
def fit(sets,arms):
 rows=sum(sets,[])
 def leaf(groups):
  keep='four_unit';score=0.
  for a in arms:
   deltas=[[r[a]-r['four_unit'] for f,r,i in z] for z in groups]
   if min(len(x) for x in deltas)<4 or any(sum(x)<0 for x in deltas):continue
   g=sum(sum(v>0 for v in x) for x in deltas);l=sum(sum(v<0 for v in x) for x in deltas)
   v=g-l-.65*math.sqrt(g+l)-.25
   if v>score:keep,score=a,v
  return score,keep
 best,model=leaf(sets)
 for f,t in [('stalkers',3),('stalkers',4),('compact',.5),('spread',17.),('spread',22.)]:
  left=[[e for e in z if e[0][f]<=t] for z in sets];right=[[e for e in z if e[0][f]>t] for z in sets]
  l,la=leaf(left);r,ra=leaf(right)
  if l+r-1.5>best and la!=ra:best=l+r-1.5;model={'feature':f,'threshold':t,'yes':la,'no':ra}
 return model
if __name__=='__main__':
 arms=['four_unit',*sys.argv[1:]];sets=[gather(s,arms) for s in ('D','V')]
 assert all(sets), 'Missing at least one natural eligible native pair'
 tree=fit(sets,arms);out=dict(arms=arms,tree=tree,splits={s:dict(eligible=len(z),score=evaluate(z,tree),individual={a:evaluate(z,a) for a in arms}) for s,z in zip(('D','V'),sets)},selection='D+V are discovery/diagnostic for this new variant; require nonnegative delta in both and penalize small support; T remains unseen for selection.')
 print(out)
 native.write(HERE/'stalker_fit.json',out)
