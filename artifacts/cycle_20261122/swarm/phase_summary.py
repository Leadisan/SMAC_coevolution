"""Summarize development-only paired native outcomes, action divergence and discordant cases."""
from analyze import HERE,quantify
import json
from collections import Counter
GROUPS={'D':['joint_focus','part_one','part_two','part_bane','part_delayed','evo_37','evo_211','evo_907','evo_end','evo_shoot','world_atomic','world_end','world_target','world_group','relief_first','relief_commit','relief_pair','peerfix_all','peerfix_end','peerfix_burst'],
        'V':['joint_focus','part_bane','pulse_actor','pulse_bane','world_end'],
        'X':['prefer_once','prefer_end','prefer_team','outlook_low','outlook_mid','outlook_cover','outlook_local','chance_early','chance_finish','chance_duel'], 'Y':['chance_early']}
def main():
    allrows={}
    for s,arms in GROUPS.items():
        for arm in arms:
            rows=quantify(s,arm)
            if not rows:continue
            b=sum(r['base']=='win' for r in rows);c=sum(r['candidate']=='win' for r in rows)
            flips=[r for r in rows if (r['base']=='win')!=(r['candidate']=='win')]
            allrows[s,arm]=dict(n=len(rows),base=b,candidate=c,gains=sum(r['candidate']=='win' for r in flips),losses=sum(r['base']=='win' for r in flips),
                   different_actions=sum(bool(r['first']) for r in rows),first_changed_survivors=dict(Counter(r['first']['alive'] for r in rows if r['first'])),
                   examples=[dict(seed=r['seed'],old=r['base'],new=r['candidate'],first=r['first']) for r in flips])
    (HERE/'phase_summary.json').write_text(json.dumps({f'{s}_{a}':v for (s,a),v in allrows.items()},indent=2)+'\n')
    print([(s,a,v['n'],v['base'],v['candidate']) for (s,a),v in allrows.items()])
if __name__=='__main__':main()
