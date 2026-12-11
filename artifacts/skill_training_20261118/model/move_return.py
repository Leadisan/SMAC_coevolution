"""Frozen before dev/fresh learned-policy comparisons: does the option actually move and return?
One bound owner per invocation. 'Move' is a submitted legal command during cooldown
>8; 'return' is a later submitted legal attack with ready cooldown reset within the
SAME invocation (target-bound or any). No implicit hits or credit for a teammate.
"""
from collections import Counter
import gzip,json,sys
from pathlib import Path
base=Path(__file__).resolve().parent
split=sys.argv[1];assert split in ('development','fresh')
if split=='fresh':assert (base/'deploy/frozen.json').is_file()
games=base.parent/'eval/games'/split
size={'development':8,'fresh':12}[split]
out={}
for plan in ['old','injured']:
 for lib in ['control','guided']:
  allseed=[]
  for seed in (171,172,173):
   a=Counter()
   for k in range(1,size+1):
    d=games/f'{plan}_{lib}_{seed}'/f'scene-{k:03d}'
    mark=json.loads((d/'completed.json').read_text())
    iv={};rs=set()
    with gzip.open(d/f"attempt-{mark['attempt']}"/'trajectory.jsonl.gz','rt') as f:
     for l in f:
      e=json.loads(l)
      if e['owner'] is not None:iv.setdefault(e['invocation'],[]).append(e)
    for rows in iv.values():
     assert len({r['owner'] for r in rows})==1 and len({r['target'] for r in rows})==1
     moves=[i for i,r in enumerate(rows) if r['owner_action'] in (2,3,4,5) and r['owner_cd']>8]
     a['invocations']+=1
     if moves:
      a['with_cooldown_move']+=1
      later=rows[moves[0]+1:]
      a['later_attack_and_reset']+=any(r['ready_attack_reset'] for r in later)
      a['later_bound_attack_and_reset']+=any(r['bound_attack_reset'] for r in later)
      a['with_observable_later_ready']+=any(r['scorable_ready'] for r in later)
   allseed.append({'seed':seed,**a})
  out[f'{plan}_{lib}']=allseed
(base/f'{split}_move_return.json').write_text(json.dumps(out,indent=2));print(json.dumps(out))
