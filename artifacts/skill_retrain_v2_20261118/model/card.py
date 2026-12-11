from pathlib import Path
from collections import Counter
import sys,json,hashlib,gzip
p=Path(__file__).resolve().parent
split=sys.argv[1];assert split in ('development','fresh')
n=8 if split=='development' else 16
if split=='fresh':assert (p/'deploy/frozen.json').is_file()
def get(arm,i):
 t=p.parent/'eval/games'/split/arm/f'scene-{i:03d}'
 mark=json.loads((t/'completed.json').read_text());d=t/f"attempt-{mark['attempt']}"
 raw=(d/'result.json').read_bytes();assert hashlib.sha256(raw).hexdigest()==mark['result_sha256']
 return json.loads(raw),d/'trajectory.jsonl.gz'
ref=[get('rule',i)[0] for i in range(1,n+1)]
win=lambda r:int(r['episode']['outcome']=='win')
card={'split':split,'scenes':n,'rule_wins':sum(map(win,ref)),'order_seeds':[171,172,173],'arms':{}}
for lib in ('parent','control','revised'):
 for plan in ('old','injured'):
  v=[];allcnt=Counter()
  for seed in card['order_seeds']:
   wins=Counter();byseed=Counter()
   for i,rr in enumerate(ref,1):
    r,path=get(f'{plan}_{lib}_{seed}',i);assert r['initial_state_sha256']==rr['initial_state_sha256']
    wins['wins']+=win(r);wins['gains']+=win(r)>win(rr);wins['losses']+=win(r)<win(rr)
    iv={}
    for line in gzip.open(path,'rt'):
     e=json.loads(line)
     if e['owner'] is not None:iv.setdefault(e['invocation'],[]).append(e)
    for rows in iv.values():
     byseed['invocations']+=1
     assert len({(e['target'],e['owner']) for e in rows})==1
     ismove=lambda e:e['owner_cd']>8 and e['owner_action'] in (2,3,4,5)
     first=next((j for j,e in enumerate(rows) if ismove(e)),None)
     byseed['owner_deaths']+=rows[-1]['owner_alive_after']==False
     byseed['active_steps']+=len(rows)
     byseed['hp_loss']-=sum(e['component_safety'] for e in rows)
     if first is None:continue
     byseed['moved']+=1; later=rows[first+1:]
     opp=[e for e in later if e['owner_cd']<=8 and e['masks'][e['owner']][6+e['target']]]
     if not opp:continue
     byseed['eligible']+=1
     e=opp[0]; byseed['first_stop']+=e['owner_action']==1
     byseed['first_bound']+=e['owner_action']==6+e['target']
     byseed['return']+=any(e['bound_attack_reset'] for e in opp)
   v.append(dict(byseed,**wins));allcnt.update(byseed)
  card['arms'][f'{lib}_{plan}']={'seeds':v,'total':dict(allcnt)}
dest=p/('deploy/cards.json' if split=='development' else 'fresh_cards.json');dest.write_text(json.dumps(card,indent=2))
for a,v in card['arms'].items():
 t=v['total'];print(a,[r['wins'] for r in v['seeds']],[t.get(k,0) for k in ('invocations','moved','eligible','first_stop','first_bound','return','owner_deaths')])
