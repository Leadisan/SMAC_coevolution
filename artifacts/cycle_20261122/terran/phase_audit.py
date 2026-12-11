"""Audit tactical triggers with named roles and native shots, retaining unchanged wins and losses."""
from summary import P,rows,gettrace
from audit_results import compare
from terminal_effects import window
from collections import Counter
import json,sys

def audit(stage,arm):
    name='join_line' if arm=='contest_heal' else ('support_shot' if stage=='R4' else 'champ')
    protocol='visible_recovery_protocol.json' if arm=='contest_heal' else 'first_contact_protocol.json'
    pr=json.loads((P/protocol).read_text());ids=pr['stage_ids' if arm=='contest_heal' else 'panels'][stage]
    z=compare(stage,arm,name,ids);samples=[];total={k:[0.,0.] for k in ['own_loss','visible_enemy_loss','own_shots_from_cooldown','steps']}; changed=0
    for entry in z['episodes']:
        j=entry['diff'];i=entry['scene']
        if not j:continue
        changed+=1;x=gettrace(stage,name,i);y=gettrace(stage,arm,i);a=x[j-1];b=y[j-1]; actors=[n for n,(p,q) in enumerate(zip(a['actions'],b['actions'])) if p!=q]
        windows=[window(t,j) for t in [x,y]]
        for k in total:
            for n in range(2): total[k][n]+=windows[n][k]
        if len(samples)<8 or (entry['after']=='win')!=(entry['before']=='win'):
            samples.append(dict(seed=entry['seed'],step=j,roles=[f'u{a}' for a in actors],original=[a['actions'][k] for k in actors],new=[b['actions'][k] for k in actors],legal=[a['masks'][k] for k in actors],reason=b['mode'],before=entry['before'],after=entry['after'],window=windows))
    out=dict(stage=stage,arm=arm,base=name,n=len(ids),first_different_actions=changed,conditioned_stats=z['stats'],window_sums=total,examples=samples)
    (P/f'{stage}_{arm}_mechanism.json').write_text(json.dumps(out,indent=2));print(stage,arm,changed,z['stats']['all'])
if __name__=='__main__':audit(*sys.argv[1:])
