"""Which initial legal supporter actually kept firing at the estimated pursuer?"""
from assess import game,HERE
from experiment import native
from micro import Track,reach,tools
from collections import Counter
import json,math
RANGE={4:7.,73:.1,74:6.}

def investigator(s,arm,i,step):
   be,br=game(s,'four_unit',i,True);ce,cr=game(s,arm,i,True);rad={p['unit_type_id']:p['shared_attributes']['radius'] for p in be['balance_audit']['profiles'].values()};track=Track()
   def state(row):
      def slim(values):return {n:{'alive':True,'position':u[1],'unit_type_id':u[0],'radius':rad[u[0]]} for n,u in values.items()}
      return {'allies':slim(row['allies']),'visible_enemies':slim(row['visible_enemies'])}
   k=step-1
   for row in br[:step]:track.update(state(row))
   l=br[k];r=cr[k];s0=state(l);a='u'+str(next(z for z in range(5) if l['actions'][z]!=r['actions'][z]));u=s0['allies'][a];foes=s0['visible_enemies'];live=s0['allies'];es=[e for e,v in foes.items() if track.follow[e]==a and math.dist(v['position'],u['position'])<reach(v,u)+1.8]
   def hit(b,e):
      v=foes[e];u=live[b];return l['masks'][int(b[1:])][6+int(e[1:])] and math.dist(u['position'],v['position'])<=reach(u,v)+.001
   support={e:[b for b in live if b!=a and hit(b,e)] for e in es}
   if not support or not max(map(len,support.values())):return dict(scene=i,matched=False)
   e=max(es,key=lambda x:len(support[x]));h=support[e]
   def actual(tr):
      end=min(k+4,len(tr)-1);out={'helper_any_shot':0,'helper_aimed_shots':0,'helper_aim_commands':0,'all_helpers':len(h)}
      for s0,s1 in zip(tr[k:end],tr[k+1:end+1]):
         for b in h:
            if b not in s0['allies'] or b not in s1['allies']:continue
            z=s1['allies'][b][4]>max(0.,s0['allies'][b][4]-8)+.5
            aimed=s0['actions'][int(b[1:])]==6+int(e[1:]);out['helper_aim_commands']+=aimed;out['helper_any_shot']+=z;out['helper_aimed_shots']+=z and aimed
      return out
   return dict(scene=i,seed=be['sc2_seed'],step=step,matched=True,protected=a,estimated_pursuers=es,elected=e,initial_helpers=h,original=actual(br),candidate=actual(cr))

if __name__=='__main__':
 case=native.read(HERE/'reports/X_learned_cover.json')['cases'];rows=[investigator('X','learned_cover',r['i'],r['first_diff']) for r in case if r['first_diff'] is not None];matched=[r for r in rows if r['matched']]
 out={'scope':'A legal ally can submit an attack on a predicted pursuer within native weapon range. Reconstruct at first actionable decision from public position history and initial masks, using per-scene audited radii. Aimed firing counts simultaneous target command and observed own weapon-cooldown reset, not target-specific damage.','all_changed':len(rows),'role_reconstructed':len(matched),'cases':rows}
 for name in ['original','candidate']:
    out[name]={'supporter_fired_any_in_window':sum(r[name]['helper_any_shot']>0 for r in matched),'supporter_issued_and_fired_same_pursuer':sum(r[name]['helper_aimed_shots']>0 for r in matched),'total_any_shots':sum(r[name]['helper_any_shot'] for r in matched),'total_aimed_shots':sum(r[name]['helper_aimed_shots'] for r in matched)}
 (HERE/'reports'/'X_support_fire.json').write_text(json.dumps(out,indent=1)+'\n');print({k:v for k,v in out.items() if k not in ['scope','cases']})
