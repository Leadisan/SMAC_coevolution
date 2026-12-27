"""Validate teammate opportunities on V13 development and recorded PPO histories only."""
import json
import sys
from collections import Counter
import numpy as np
from paper_coev.coev_v13.archive import read_episode
from paper_coev.protocol import assert_paired
from query import SEEDS,HERE,DIR,read,digest,sha,contracts,viability,data


def events(rows):
    # Each triple contains (step index, ally slot, skill id).
    x,y=[[(t,i) for t,r in enumerate(rows) for i,a in enumerate(r) if a==k] for k in '23']
    c=Counter(games=1,active3=int(bool(y)),active2=int(bool(x)),both=int(bool(x and y)))
    if x and y:
        c.update(diff4=any(abs(a-b)<=4 and i!=j for a,i in x for b,j in y),
                 parallel=any(a==b for a,i in x for b,j in y),
                 old_first4=any(0<b-a<=4 and i!=j for a,i in x for b,j in y),
                 handover=any(abs(a-b)==1 and i==j for a,i in x for b,j in y))
    return c


def replay(ref,rec,menus):
    plans={'original':ref['plan']}
    plans.update({n:contracts.overlay(ref['plan'],'3',v) for n,v in menus.items()})
    total={n:Counter() for n in plans}
    targeted={n:Counter() for n in menus}
    flags={n:[] for n in plans}
    for e in rec['episodes']:
        trace=e['planner_telemetry']['trace'][:-1]
        history={n:[] for n in plans}
        for t,f in enumerate(trace):
            assert 'route_inputs' in f
            state=viability._state(f,True)
            if not t:
                routes={n:contracts.Route(p,{**ref['lib'],'3':dict(task=menus.get(n,{}))},state)
                        for n,p in plans.items()}
            for n,router in routes.items():
                groups=router.assign(state.copy())
                owners=['base']*5
                for k,m in groups.items():
                    for i in np.flatnonzero(m):
                        assert owners[i]=='base'
                        owners[i]=k
                if n=='original':
                    assert owners==f['roles']
                history[n].append(owners)
                router.last=np.asarray(f['commands'],int)
        for n,rows in history.items():
            c=events(rows)
            c['takes_old_slot']=int(any(a=='2' and b=='3' for x,y in zip(history['original'],rows,strict=True)
                                         for a,b in zip(x,y,strict=True)))
            total[n].update(c)
            flags[n].append(bool(c['diff4']))
            # Additional descriptive breakdown only. Rows in a candidate's
            # preferred stratum are a subset, not its on-policy samples.
            frame=trace[0]['route_inputs']
            spec=dict(ally_team=[('stalker','zealot','colossus')[i] for i in frame['types']],
                      ally_start_positions=frame['xy'])
            if n in menus and contracts.matches(spec,menus[n],0):
                targeted[n].update(c)
                targeted[n]['ref_active2']+=any('2' in r for r in history['original'])
    out={}
    for k in 'ab':
        old,new=flags['base_'+k],flags['guide_'+k]
        out[k]=dict(gain=sum(y and not x for x,y in zip(old,new)),loss=sum(x and not y for x,y in zip(old,new)))
    return dict(counts=total,matched=out,targeted=targeted)


def train(tag):
    d=DIR/'jobs'/tag
    j=read(d/'job.json')
    assert j['kind']=='train' and j['round']==3
    receipt=read(d/'ok.json')
    assert receipt==dict(job=digest(j),sha=sha(d/'result.json'),code=0)
    r=read(d/'result.json')
    assert r['job_sha']==digest(j)
    c=Counter()
    streams={k:Counter() for k in ('composition_layout','layout','natural')}
    for ep in r['archive']['episodes']:
        c.update(truncated=ep['win'] is None)
        keys=ep['entries']
        stream=streams['composition_layout' if ep['env']<4 else 'layout' if ep['env']<6 else 'natural']
        stream.update(games=1,active2='2' in keys,active3='3' in keys,both='2' in keys and '3' in keys)
        if '2' in keys and '3' in keys:
            rows=[f['roles'] for f in read_episode(r,ep['i'])[:-1]]
            v=events(rows)
            assert v['both']==1
            c.update(v)
            stream.update(diff4=v['diff4'],parallel=v['parallel'])
        else:
            c.update(games=1,active2='2' in keys,active3='3' in keys)
    stats=r['stats']
    assert c['active3']==stats['active_episodes']
    return dict(tag=tag,sha=receipt['sha'],episodes=c,frames=stats['frames'],
                streams=streams,fallbacks=stats['fallback_resets'],sample=j['lib']['3']['task']['sample'],
                concurrent=stats.get('parallel_2',0),steps=stats['steps'])


def process(s,phase):
    d=DIR/'seeds'/f's{s}'/'decisions'
    original=read(d/'updated.json')['menu']
    files=sorted((DIR/'jobs').glob(f's{s}_dev_pilot3_128_*/job.json'))
    jobs=[read(f) for f in files]
    ref,=[j for j in jobs if '2' in j['lib'] and '3' not in j['lib']]
    reference,rec=data(ref['tag'],'pilot3_128')
    assert ref['plan']==read(d/'D_plan2.json')['history']['plan']
    result=dict(ref=ref['tag'],ref_wins=rec['wins'])
    if phase=='guide':
        a=read(HERE/'calls'/f's{s}'/'accepted.json')
        assert a['model_requested']=='gpt-6.3-astra' and a['effort']=='high'
        m={'base_'+k:v for k,v in original.items()}
        m.update({'guide_'+k:v for k,v in a['answer'].items()})
        result.update(replay(reference,rec,m))
    else:
        for k,t in original.items():
            tasks=[j for j in jobs if '2' in j['lib'] and j['lib'].get('3',{}).get('task')==t]
            job,=tasks
            _,game=data(job['tag'],'pilot3_128')
            assert_paired(rec,game)
            entry=Counter()
            for a,b in zip(rec['episodes'],game['episodes'],strict=True):
                entry.update(events([f['roles'] for f in b['planner_telemetry']['trace'][:-1]]))
                entry.update(saved=b['won']>a['won'],lost=b['won']<a['won'])
            tr=[read(f) for f in (DIR/'jobs').glob(f's{s}_train_3_*/job.json')]
            pair=[j for j in tr if '2' in j['lib'] and j['lib']['3']['task']==t]
            assert len(pair) in [1,2]
            finished=next((j for j in pair if j['phase']=='finish'),None)
            p=next(j for j in pair if j['phase']=='pilot')
            result[k]=dict(name=t['name'],pilottag=job['tag'],pilot_wins=game['wins'],
                games=entry,chosen=finished is not None,training=train(p['tag']))
            if phase=='finish' and finished:
                result[k]['continued']=train(finished['tag'])
    return result


if __name__=='__main__':
    phase=sys.argv[1]
    assert phase in ('pilot','finish','guide')
    out={}
    for s in SEEDS:
        out[s]=r=process(s,phase)
        print(s,r['ref_wins'],flush=True)
        if phase=='guide':
            for n,c in r['counts'].items():print(n,dict(c))
            print(r['matched'])
        else:
            for k in 'ab':
                y=r[k]
                print(k,y['chosen'],y['pilot_wins'],dict(y['games']),dict(y.get('continued',y['training'])['episodes']))
    (HERE/f'{phase}.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
