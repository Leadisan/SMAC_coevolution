"""Verify first differing command, cumulative exchange and weapon reset evidence on common traces."""
from collections import Counter
from enemy_observe import verified_shots
from run_solo import HERE,read


def compare(b,c,watch=False):
    assert (b['initial'],b['prefix'],b['memory'])==(c['initial'],c['prefix'],c['memory'])
    output=dict(seed=b['seed'],before=b['outcome'],after=c['outcome'],
         win_delta=int(c['outcome']=='win')-int(b['outcome']=='win'),change=None)
    rb,rc=b['windows'],c['windows']
    if not rb:
        assert not rc and (b['steps'],b['outcome'])==(c['steps'],c['outcome']);return output
    start=b['start']; assert start==c['start']
    t=None
    for x,y in zip(rb,rc):
        assert x['t']==y['t'] and x['hp0']==y['hp0'] and x['actual_living']==y['actual_living']
        if x['orders']!=y['orders']:t=x['t'];break
        assert x['hp1']==y['hp1'] and x['shots'][0]==y['shots'][0]
    if t is None:
        assert len(rb)==len(rc) and b['outcome']==c['outcome'];return output
    def local(g):
        rows=g['windows']; first=rows[t-start];k=min(t-start+3,len(rows)-1);last=rows[k]
        own=first['hp0'][0]-last['hp1'][0];enemy=first['hp0'][1]-last['hp1'][1]
        fire=next((r for r in rows[t-start:] if r['shots'][0]),None)
        terminal=rows[-1]
        return dict(taken=round(own,3),dealt=round(enemy,3),exchange=round(enemy-own,3),
            own_shots=sum(r['shots'][0] for r in rows[t-start:k+1]),
            enemy_shots=sum(verified_shots(g)[t-start:k+1]) if watch else None,
            next_shot_delay=fire['t']-t if fire else None,
            own_loss_until_next_shot_or_terminal=round(first['hp0'][0]-(fire or terminal)['hp1'][0],3),
            terminal_own=terminal['hp1'][0],terminal_enemy=terminal['hp1'][1])
    left,right=local(b),local(c)
    output['change']=dict(t=t,pair=rc[t-start]['obs']['pair'] if rc[t-start]['obs'] else None,
             actual_living=rb[t-start]['actual_living'],baseline_order=rb[t-start]['orders'],
             candidate_order=rc[t-start]['orders'],obs=rc[t-start]['obs'],base=left,candidate=right,
             delta={k:round(right[k]-left[k],3) for k in left if right[k] is not None and left[k] is not None})
    return output


def statistics(rows):
    changes=[r['change'] for r in rows if r['change']]
    return dict(n=len(rows),before_wins=sum(r['before']=='win' for r in rows),after_wins=sum(r['after']=='win' for r in rows),
       gained=sum(r['win_delta']>0 for r in rows),lost=sum(r['win_delta']<0 for r in rows),changed=len(changes),
       improved4=sum(c['delta']['exchange']>=1 for c in changes),worse4=sum(c['delta']['exchange']<=-1 for c in changes),
       total_exchange4=round(sum(c['delta']['exchange'] for c in changes),3),
       own_loss_to_next_shot_delta=round(sum(c['delta']['own_loss_until_next_shot_or_terminal'] for c in changes),3),
       compared_enemy_shots_delta=sum(c['delta'].get('enemy_shots',0) for c in changes) if changes and all('enemy_shots' in c['delta'] for c in changes) else None)


def games(stage,idx,mode):
    return read(HERE/f'games/{stage}/{idx:03}/{mode}/result.json')
