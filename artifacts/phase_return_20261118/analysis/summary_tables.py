"""Display audited numbers for the Chinese research note."""
import json
from pathlib import Path
root = Path(__file__).resolve().parents[1]
def load(path):
    return json.loads((root/path).read_text())

for split in ['development','fresh']:
    main = load(f'evaluation/{split}_cards.json')
    shadow=load(f'analysis/{split}_shadow.json')['totals']
    mech=load(f'analysis/{split}_return_rule.json')
    joint=load(f'analysis/{split}_joint.json')
    print(split,'rule',main['rule_wins'],'immediate rule',mech['rule_wins'], 'same states',shadow['first'])
    for key,entry in main['arms'].items():
        print(key, {k:entry[k] for k in ['wins','invocations','move_windows','route_opportunity_windows','any_move_first_safer_opportunity','safer_move_first_safer_opportunity','eligible_windows','successful_windows','success_eligible_after_first_move_displaced','first_eligible_choice_counts','per_seed_success_eligible_moved_invocations','hp_loss_per_owner_step']})
    print('paired',main['paired'])
    print('immediate rule',mech['pairs'],mech['counts'])
    print('selected/inc',joint['contrasts'])
    print('safe+return',[(k,[v.get(f'safer_direction_displaced_{m}',0) for m in ('opps','returns')]) for k,v in joint['counts'].items()])
    print('example',next((e for e in joint['joint_examples'] if e['gate']=='injured' and e['kind']=='revised'),None))
print('deploy',load('model/deploy/frozen.json'))
