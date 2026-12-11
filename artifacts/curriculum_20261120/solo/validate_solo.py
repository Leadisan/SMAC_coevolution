"""Independent native whole-game and local-ability checks for the frozen public executors."""
from collections import Counter,defaultdict
from statistics import median
from fit import comparison,summary
from run_solo import HERE,read,write,sha


def seen(rows):
    return [r for r in rows if r['obs']]


def first_fire(rows,start):
    return next((r['t']-start for r in rows if r['t']>=start and r['shots'][0]),None)


def inspect(arm):
    n=read(HERE/'protocol.json')['fresh_n']
    pairs=[]
    rates=Counter()
    typed=defaultdict(Counter)
    first_fire_times=[]
    ledger=[]
    for idx in range(n):
        folder=HERE/'games/fresh'/f'{idx:03}'
        b=read(folder/'baseline/result.json');c=read(folder/arm/'result.json')
        pair=comparison(b,c,'fresh');pairs.append(pair)
        source=b['windows']; test=c['windows']
        assert (len(source)==0)==(len(test)==0)
        if not source:
            assert (b['outcome'],b['steps'])==(c['outcome'],c['steps'])
            continue
        initial=source[0]
        assert seen(source)[0]['obs']['pair']==seen(test)[0]['obs']['pair']
        assert initial['t']==test[0]['t']
        # Independently compare the chronologically identical prefix up to the first changed command.
        for r,q in zip(source,test):
            if c['first_change'] is not None and r['t']>c['first_change']:break
            assert (r['t'],r['hp0'],r['actual_living'])==(q['t'],q['hp0'],q['actual_living'])
            if r['t']!=c['first_change']:
                assert (r['orders'],r['hp1'],r['shots'])==(q['orders'],q['hp1'],q['shots'])
        if c['first_change'] is None:
            assert len(source)==len(test) and (b['outcome'],b['steps'])==(c['outcome'],c['steps'])
        rates['games_with_online_opportunity']+=1
        nfoe=initial['actual_living'][1]
        rates['true_duel_at_first_public_opportunity' if nfoe==1 else 'multiple_true_enemies_at_first_public_opportunity']+=1
        if any(r['actual_living']==[1,1] and r['obs'] for r in source):
            rates['games_containing_observable_true_duel']+=1
        first=initial['t']
        oldshot=first_fire(source,first);newshot=first_fire(test,first)
        rates['first_observable_shot_delay_same']+=int(oldshot==newshot)
        rates['candidate_observable_first_shot']+=int(newshot is not None)
        rates['candidate_first_shot_within_four']+=int(newshot is not None and newshot<4)
        if newshot is not None:first_fire_times.append(newshot)
        rates['entire_packet_4step_exchange_same']+=int(abs(pair['metrics']['exchange'])<0.01)
        for r in seen(test):
            o=r['obs'];cmd=o['new'];grp=typed[o['pair']]
            grp['decisions']+=1
            if r['actual_living']==[1,1]:grp['true_duel_decisions']+=1
            grp['attack_orders' if cmd>=6 else ('cardinal_orders' if cmd>=2 else 'stop_orders')]+=1
            grp['native_shot_resets']+=r['shots'][0]
            if o.get('decision')=='fallback':rates['fallback_decisions']+=1
        ledger.append(dict(seed=b['seed'],step=first,first_known_pair=initial['obs']['pair'],
              true_enemies_at_first_public_opportunity=nfoe,base_first_fire=oldshot,new_first_fire=newshot,
              base_first_living_allied_shot_within_four=oldshot is not None and oldshot<4,
              new_first_living_allied_shot_within_four=newshot is not None and newshot<4))
    stats=summary(pairs)
    if stats['win_gain']==stats['win_loss']==0:
        stats['one_sided_95pct_upper_on_probability_of_win_indicator_disagreement']=round(1-.05**(1/n),5)
    write(HERE/f'fresh_{arm}_pairs.json',pairs)
    write(HERE/f'fresh_{arm}_windows.json',ledger)
    return dict(whole_game=stats,observed=dict(rates),first_shot_median_steps=median(first_fire_times) if first_fire_times else None,actions_by_pair=typed)


if __name__=='__main__':
    models={mode:inspect(mode) for mode in ('press','edge','learned')}
    write(HERE/'fresh_validation.json',models)
    old=read(HERE/'frozen.json')
    assert not old['policy']
    write(HERE/'selected.json',dict(accepted={},fitted_model='learned_model.json',
        executable_class='learned_contact.LearnedContact',ability='one friendly, one visible enemy; enter SMAC attack range and attack',
        evidence_sha=sha(HERE/'fresh_validation.json'),automatic_promotion=False,
        notes='No solo alternative met preregistered development promotion gate. Fitted skill evaluated independently as an explicit reconstruction of the existing behavior.'))
    for mode,info in models.items():
        d=info['whole_game'];print(mode,d['baseline_wins'],d['candidate_wins'],d['changed'],d['improve4'],d['worsen4'], info['observed'])
