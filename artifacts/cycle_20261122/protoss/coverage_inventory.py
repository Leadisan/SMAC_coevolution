from history import *
from collections import Counter
def counters(jobs):
    cases={};num=0
    for s,a,i in dict.fromkeys(jobs):
        ok=(native.home(s,a,i)/'completion.json').exists();cases.setdefault((s,i),[]).append(ok);num+=ok
    return dict(scheduled_distinct_native_trials=len(set(jobs)),valid_completed_trials=num,scheduled_cases=len(cases),cases_with_every_listed_arm=sum(all(v) for v in cases.values()),sample_expansion_unstarted=len(set(jobs))-num)
def planned(row):
    script=row['script'];args=[t for t in row['args'] if t]
    def episodes(s):return native.read(native.manifest(s))['episodes']
    def jobs(cs,aa):return [(s,a,i) for s,i in cs for a in aa]
    def limited(spec,n,rule=lambda e:True):return [(s,i) for s in spec for i,e in enumerate(episodes(s)[:n],1) if rule(e['episode_config'])]
    def selected(f):
        rs=native.read(HERE/'reports'/f);return [(r.get('s',r.get('panel')),r.get('i',r.get('scene'))) if isinstance(r,dict) else tuple(r) for r in rs]
    if script=='study.py':return jobs(limited(args[1].split(','),10000),args[2].split(','))
    if script=='screen.py':return jobs([(args[0],i) for i in range(int(args[2]),int(args[3])+1)],args[1].split(','))
    if script=='menu_train_games.py':return jobs(limited(('arch_D','arch_V'),40,lambda c:'stalker' in c['team_gen']['ally_team']),('protected_shot','pair_release','rare_retap'))
    if script=='quorum_batch.py':return jobs(limited(args[0].split(','),int(args[1]),lambda c:'stalker' in c['team_gen']['ally_team']),args[2].split(','))
    if script=='helper_panel.py':
        cs=[]
        for s,n in [('arch_D',42),('arch_V',42),('learn',48)]:cs+=limited([s],n,lambda c:c['team_gen']['ally_team'].count('stalker')>=2)
        return jobs(cs,['help_follow','help_pulse'])
    if script=='cooled_panel.py':return jobs(limited(['learn','fresh'],48,lambda c:c['team_gen']['ally_team'].count('stalker')>=2),['protected_quorum','cool_commit','cool_pulse'])
    if script=='chain_panel.py':return jobs(limited(['learn','check'],64),['protected_quorum','finish_chain'])
    if script=='turn_batch.py':return jobs(selected('return_fire_case_selection.json'),['protected_quorum','turn_pulse','turn_focus'])
    if script=='wave_cases.py':return jobs(selected('isolate_development_selection.json'),['protected_quorum','wave_press','wave_shoot'])
    if script=='deficits.py':return jobs(selected('deficit_opportunities.json'),['protected_quorum','recover_burst','recover_draw'])
    if script=='endgame_panel.py':return jobs(selected('last_pair_opportunities.json'),['protected_quorum','duo_primary','duo_chain'])
    if script=='lure_panel.py':
        def spread(c):
            tm=c['team_gen']['ally_team'];p=c['ally_start_positions']['item'];return 'colossus' not in tm and tm.count('stalker')>=4 and max(math.dist(x,y)for x in p for y in p)>6
        return jobs(limited(['arch_D','arch_V','arch_X','arch_Y','learn','check','fresh'],10000,spread),['protected_quorum','lure_hold','lure_pulse'])
    if script=='late_probe.py':
        cs=[]
        for s in args[0].split(','):
            for i in range(1,int(args[2])+1):
                ep,tr=archived(s,i,'expanded',True)
                if any(len(r['allies'])<=2 and r['visible_enemies'] for r in tr):cs.append(('arch_'+s,i))
        return jobs(cs,args[1].split(','))
    if script=='warm_development.py':return [tuple(t) for t in native.read(HERE/args[0])['jobs']]
    raise KeyError((script,args))
if __name__=='__main__':
    everything={s.name:{a.name:len(list(a.glob('*/completion.json'))) for a in sorted(s.iterdir())} for s in sorted((HERE/'games').iterdir())};all_games=sum(sum(q.values()) for q in everything.values());formal={'A','B','C','holdA','holdB','holdC','round2_reference_A','round2_reference_B','round2_reference_C'};nformal=sum(sum(everything[s].values()) for s in formal);assert nformal==1500
    ext=native.read(HERE/'extension_queues_cancelled.json');queues=[dict(script=v['script'],args=v['args'],coverage=counters(planned(v))) for v in ext['cancelled_submitters']]
    native.write(HERE/'reports'/'coverage_by_panel_arm.json',dict(official=nformal,all_registered_successful_native_games=all_games,development=all_games-nformal,missing_receipt_means_no_valid_trial=True,by_panel_arm=everything,optional_queue_execution=queues,note='Overlapping job sets share one native case receipt, so their counts are not additive. Formal arms and committed causal ablations are complete. Four warm-engine parity replays are recorded separately and not included.'))
    print('unique official/development',nformal,all_games-nformal);print([(z['script'],z['coverage']['valid_completed_trials'],z['coverage']['scheduled_distinct_native_trials']) for z in queues])
