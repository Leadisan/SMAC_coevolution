from collections import Counter
from statistics import median
from coverage3 import earliest
from enemy_observe import verified_shots
from evaluate_v2 import chance
from paired_outcome import compare,games,statistics
from run_solo import HERE,read,write,sha


def fixed(g,anchor):
    rows=g['windows'];start=g['start'];i=anchor-start
    first=rows[i];stop=min(i+3,len(rows)-1);end=rows[stop]; shots=verified_shots(g)
    fire=next((w for w in rows[i:] if w['shots'][0]),None)
    taken=first['hp0'][0]-end['hp1'][0];dealt=first['hp0'][1]-end['hp1'][1]
    return dict(taken=round(taken,3),dealt=round(dealt,3),exchange=round(dealt-taken,3),
       own_shots=sum(w['shots'][0] for w in rows[i:stop+1]),enemy_shots=sum(shots[i:stop+1]),
       next_shot=fire['t']-anchor if fire else None,terminal=[*rows[-1]['hp1']],
       before_next_own_shot_or_terminal_lost=round(first['hp0'][0]-(fire or rows[-1])['hp1'][0],3))


def analyze(pairs):
    vals=[]
    for b,c,t in pairs:
        item=compare(b,c,True)
        l,r=fixed(b,t),fixed(c,t)
        keys=('taken','dealt','exchange','own_shots','enemy_shots','before_next_own_shot_or_terminal_lost')
        item['anchor']=dict(t=t,base=l,candidate=r,delta={k:round(r[k]-l[k],3) for k in keys})
        vals.append(item)
    improved=sum(x['anchor']['delta']['exchange']>=1 for x in vals)
    worse=sum(x['anchor']['delta']['exchange']<=-1 for x in vals)
    eligible=[x for x in vals if x['anchor']['delta']['exchange']>=1 and
        (a:=x['anchor']['base']['next_shot']) is not None and (b:=x['anchor']['candidate']['next_shot']) is not None and b<=a]
    result=statistics(vals)
    result.update(anchor_net_improved=improved,anchor_net_worse=worse,anchor_local_exact_sign_p=chance(improved,worse),
       anchor_delta_sums={k:round(sum(x['anchor']['delta'][k] for x in vals),3) for k in
           ('taken','dealt','exchange','own_shots','enemy_shots','before_next_own_shot_or_terminal_lost')},
       anchor_same_time_to_fire=sum(x['anchor']['base']['next_shot'] is not None and
            x['anchor']['candidate']['next_shot']==x['anchor']['base']['next_shot'] for x in vals),
       anchor_first_fire_known_both=sum(all(x['anchor'][m]['next_shot'] is not None for m in ('base','candidate')) for x in vals),
       improved_without_missed_next_shot=[x['seed'] for x in eligible],pairs=vals)
    return result


def controlled():
    src=read(HERE/'drill.json')
    pairs=[]
    for i in range(len(src['episodes'])):
        g,h=games('drill',i,'shoot'),games('drill',i,'space3.5')
        window=earliest(g['windows'])
        t=window['t'] if window else 1
        pairs.append((g,h,t))
    return analyze(pairs)


def matched():
    selected=read(HERE/'coverage_selected.json');cases=selected['public_cases']
    assert selected['screened']<=read(HERE/'coverage_protocol.json')['cap']
    known={s['idx']:s for s in cases};public=[]
    for i in range(selected['screened']):
        g=games('coverage3',i,'baseline');w=earliest(g['windows'])
        if w:
            assert known[i]['t']==w['t'] and known[i]['actual']==w['actual']
            public.append(i)
    assert public==[s['idx'] for s in cases]
    results={}
    for group in ('true','hidden'):
        cohort=[s for s in cases if (s['actual']==[1,1])==(group=='true')]
        by_control={}
        for control in ('baseline','shoot'):
            pairs=[]
            for s in cohort:
                i=s['idx'];b=games('coverage3',i,control);h=games('coverage3',i,'space3.5')
                if control=='shoot':
                    assert b['branch_step']==h['branch_step']==s['t']
                    assert b['branch_prefix']==h['branch_prefix'] and b['branch_memory']==h['branch_memory'] and b['branch_memory']
                pairs.append((b,h,s['t']))
            by_control[control]=analyze(pairs)
        results[group]=by_control
    return dict(screening=selected,comparisons=results)


if __name__=='__main__':
    import sys
    if sys.argv[1]=='drill':
        r=controlled();write(HERE/'drill_validation.json',r)
        print({k:v for k,v in r.items() if k not in ('pairs','improved_without_missed_next_shot')})
    else:
        r=matched();write(HERE/'coverage_validation.json',r)
        true=r['comparisons']['true'];a=true['shoot'];b=true['baseline'];support=r['screening']['target']
        pilot=a['anchor_net_improved']>a['anchor_net_worse'] and a['after_wins']>=a['before_wins'] and b['after_wins']>=b['before_wins'] and len(a['improved_without_missed_next_shot'])>=2
        write(HERE/'final_admission.json',dict(pilot_local_specialty=pilot,broad_natural_coverage=support>=24,
            default_five_vs_five_policy='split_muster',original_random_round2_wins=[73,73],
            supported_general_contact=read(HERE/'admission.json')['pilot_supported_general_contact'],
            controlled_full_health=sha(HERE/'drill_validation.json'),natural_five_vs_five=sha(HERE/'coverage_validation.json'),
            executable='contact_v2.ContactV2',checkpoint=sha(HERE/'special_frozen.json'),
            preregistration=sha(HERE/'coverage_admission.json')))
        print(r['screening']['screened'],r['screening']['target'],pilot)
        for control,c in true.items():print(control,{k:v for k,v in c.items() if k not in ('pairs','improved_without_missed_next_shot')})
