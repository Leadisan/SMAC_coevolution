import json,sys
from pathlib import Path
p=Path(__file__).resolve().parent
name=sys.argv[1]
d=json.loads((p/f'{name}_cards.json').read_text())
print(f"{d['games']} real games, whole rule wins={d['rule_wins']}/{d['scenarios']}")
for n,a in d['arms'].items():
    c=a['all']
    def show(k):return c[k]
    print(n,a['wins'],'inv/moved',c['invocations'],c['moved_calls'],'chose / real / all',c['route_first_chosen_lower'],c['route_actual_move_lower'],c['route_windows'],'return/combo',c['return_accepted_bound_reset_calls'],c['return_eligible_calls'],c['route_actual_and_return'],'unknown',c['route_unknown_actual'])
for n in ['injured_revised_minus_control','injured_revised_minus_parent','injured_revised_minus_human','P1_minus_P0_interaction_revised_minus_parent']:
    print(n,d['paired'][n])
