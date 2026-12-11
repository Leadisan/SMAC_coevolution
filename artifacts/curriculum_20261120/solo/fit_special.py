from paired_outcome import compare,statistics,games
from run_solo import HERE,read,write,sha

if __name__=='__main__':
    cases=read(HERE/'extra.json')
    records={};scores=[]
    for mode in ('shoot','chase','space1.5','space2.5','space3.5'):
        vs_shoot=[];vs_inc=[]
        for i,c in enumerate(cases['sources']):
            base=games('extra',i,'baseline');shoot=games('extra',i,'shoot');test=games('extra',i,mode)
            assert base['outcome']==c['outcome'] and base['seed']==cases['episodes'][i]['sc2_seed']
            vs_shoot.append(compare(shoot,test));vs_inc.append(compare(base,test))
        sv=statistics(vs_shoot);iv=statistics(vs_inc)
        records[mode]=dict(vs_shoot=sv,vs_incumbent=iv,shoot_pairs=vs_shoot,incumbent_pairs=vs_inc)
        if mode.startswith('space') and iv['after_wins']>=iv['before_wins'] and (sv['improved4']>=2 or sv['gained']>sv['lost']):
            scores.append((sv['after_wins'],-sv['own_loss_to_next_shot_delta'],-float(mode[5:]),mode))
    chosen=max(scores)[-1] if scores else None
    write(HERE/'special_frozen.json',dict(chosen=chosen,comparisons=records,
       model_sha=sha(HERE/'contact_v2.py'),protocol_sha=sha(HERE/'revision_protocol.json'),
       status='frozen before independent second-round candidate games'))
    for m,v in records.items():print(m,v['vs_shoot']['after_wins'],v['vs_shoot']['improved4'],v['vs_shoot']['worse4'],v['vs_shoot']['own_loss_to_next_shot_delta'],v['vs_incumbent']['before_wins'])
    print('chosen',chosen)
