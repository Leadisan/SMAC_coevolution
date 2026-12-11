"""Development-only opportunity census at the first observed friendly disappearance."""
from collections import Counter
from pathlib import Path
from audit import HERE,read,write,get_trace
from features import action_target,proposed_relay,in_range
from fit import choose

old=HERE.parents[1]/'cycle_20261122/terran'
frozen=read(HERE/'tree.json')['tree']
r5={r['seed']:r for r in read(HERE/'validation.json')['records']}
def status(f):
    guns={a:u for a,u in f['allies'].items() if u[0]!=54}
    foes={e:v for e,v in f['enemies'].items() if v[0]!=54}
    attainable={e:[a for a in guns if f['masks'][int(a[1:])][6+int(e[1:])]] for e in foes}
    common={e:[a for a in ids if guns[a][3]<=8 and in_range(guns[a],foes[e])] for e,ids in attainable.items()}
    widest=max((len(actors) for actors in common.values()),default=0)
    any_ground=any(attainable.values())
    near_agents=[a for a,u in guns.items() if u[3]<=8 and any(in_range(u,v) for v in foes.values())]
    return ('no_legal_ground' if not any_ground else 'no_ready_pair_same_ground' if widest<2 else 'ready_pair_same_ground',
            bool(near_agents),widest)
def study(split,source,ref):
    r=read(ref/'result.json');tr=get_trace(ref/'trace.json.gz')
    k=next((j for j in range(len(tr)-1) if tr[j]['allies'].keys()-tr[j+1]['allies'].keys()),None)
    if k is None:return dict(split=split,seed=r['seed'],outcome=r['outcome'],observed_casualty=False)
    dead=sorted(tr[k]['allies'].keys()-tr[k+1]['allies'].keys())
    across=[status(fr) for fr in tr[:k+1]];label,near,n=across[-1]
    relay=[proposed_relay(tr[j],tr[j]['actions'],tr[j-1],True) for j in range(1,k+1)]
    proxy=0
    for j in range(max(0,k-2),k):
        for a,u in tr[j]['allies'].items():
            if u[0]==54 or a not in tr[j+1]['allies']:continue
            proxy+=tr[j+1]['allies'][a][3]>max(0,u[3]-8)+.5
    gate=None
    if split=='R5':
        a=r5[r['seed']]
        if a['step'] is None:gate='never_offered'
        elif a['step']>k+1:gate='offered_after_casualty'
        elif choose(frozen,a['x']):gate='accepted_before_or_at_casualty'
        else:gate='declined_before_or_at_casualty'
    return dict(split=split,seed=r['seed'],outcome=r['outcome'],observed_casualty=True,last_step=k+1,dead=dead,
        dying_unit_types=[tr[k]['allies'][a][0] for a in dead],last_category=label,next_interval_native_ready=near,
        prior_two_intervals_shot_proxy=proxy,ready_pair_max_before=max(x[2] for x in across),
        any_legal_ground_by_casualty=any(x[0]!='no_legal_ground' for x in across),
        narrow_relay_was_possible=any(relay),narrow_relay_on_last_step=bool(relay[-1]) if relay else False,tree_decision=gate)
def summarize(rows):
    visible=[r for r in rows if r['observed_casualty']]
    return dict(n=len(rows),observable_casualty=len(visible),last_frame=dict(Counter(r['last_category'] for r in visible)),
             by_casualty_ever_legal=sum(r['any_legal_ground_by_casualty'] for r in visible),
             by_casualty_ever_ready_pair=sum(r['ready_pair_max_before']>=2 for r in visible),
             by_casualty_narrow_relay_possible=sum(r['narrow_relay_was_possible'] for r in visible),
             last_no_manual_but_native_ready=sum(r['last_category']=='no_legal_ground' and r['next_interval_native_ready'] for r in visible),
             last_no_manual_but_recent_shot=sum(r['last_category']=='no_legal_ground' and r['prior_two_intervals_shot_proxy']>0 for r in visible),
             last_and_prior_two_no_shot=sum(r['last_category']=='no_legal_ground' and r['prior_two_intervals_shot_proxy']==0 for r in visible),
             tree_decision=dict(Counter(r['tree_decision'] for r in visible if r['tree_decision'] is not None)),
             any_dead_healer=sum(54 in r['dying_unit_types'] for r in visible))
def main():
    records=[]
    for stage,p,game in [('R5',old/'panels/R5.json',old/'games/R5'),('Dev',HERE/'panels/Dev.json',HERE/'games/Dev')]:
        for i,e in enumerate(read(p)['episodes'],1):
            med='medivac' in e['episode_config']['team_gen']['ally_team']
            ref=game/('join_line' if stage=='Dev' or med else 'champ')/f'{i:03}'
            records.append(study(stage,game,ref))
    stats={}
    for label in ['Dev','R5','all']:
        subset=[r for r in records if label=='all' or r['split']==label]
        stats[label]={k:summarize([r for r in subset if (r['outcome']=='win')==(k=='wins')]) for k in ('wins','nonwins')}
    write('development_opportunity_gaps.json',{'definitions':{'time':'last public frame before first observed allied disappearance between successive frames. Terminal-only death with no next frame is excluded.','ready_pair':'two combatants both have legal command, are in native range, and cool down within 8 loops for the same visible ground enemy','relay':'frozen narrow assignment evaluated against realized base action history, not a hypothetical rollout','tree':'R5 only, first true branch divergence from complete recorded development pair. The 24-new-game Dev panel has no pure tree counterfactual','release':'own cooldown reset indicates release, not verified target/hit'},'records':records,'statistics':stats})
    print('R5 nonwins',stats['R5']['nonwins'])
    print('joint nonwins',stats['all']['nonwins'])
    print('joint wins',stats['all']['wins'])
if __name__=='__main__':main()
