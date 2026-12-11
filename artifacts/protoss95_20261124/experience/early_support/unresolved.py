from pathlib import Path
from collections import Counter
import json
HERE=Path(__file__).resolve().parent;E=HERE.parent
def read(p):return json.loads(p.read_text())
def main():
    m={r['seed']:r for r in read(HERE/'matrix.json')};old={r['seed']:r for r in read(E/'all_openings.json') if r['role']=='development'}
    cs=read(HERE/'combined_development.json')['losses'];groups={};items=[]
    for r in cs:
        i=r['seed'];x=old[i];b=m[i];has=bool(r['early_win_arms'] or r['any_prior']);q=groups.setdefault('paired_winner' if has else 'unresolved',Counter())
        q['n']+=1;q['scattered']+=int(x['diameter']>9);q['4plus_stalker']+=x['roster'].count(74)>=4
        q['killed_four']+=x['enemy_losses']==4;q['ever_led']+=int(x['had_lead'])
        q['duel']+=bool(x.get('late_duel'));q['original_took_enemy_first']+=x['first']=='enemy'
        if not has:
            impacts=[]
            for arm,t in b['trials'].items():
                base,alternative=t['local'];keys=('subject_hp_four','helper_hp_four');pair=[]
                for key in keys:
                    av=base[key] or 0.;bv=alternative[key] or 0.;pair.append(round(bv-av,2))
                impacts.append([arm,*pair])
            items.append(dict(seed=i,roster=x['roster'],spread=x['diameter'],opponents_lost=x['enemy_losses'],led=x['had_lead'],
                              opening=x['path'],actual_actions=b['branches'],bound=b['anchor'],four_beat_hp_changes=impacts,late_duel=x.get('late_duel')))
    (HERE/'unresolved_development.json').write_text(json.dumps(dict(groups=groups,rows=items),indent=1))
    print(dict(groups))
if __name__=='__main__':main()
