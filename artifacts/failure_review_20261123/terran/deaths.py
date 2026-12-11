"""Decode native replay tracker casualties; events are retrospective, never policy inputs."""
from collections import Counter,defaultdict
from functools import lru_cache
import mpyq
from s2protocol import versions
from census import ART,HERE,read,dump


@lru_cache(maxsize=8)
def schema(build):
    return versions.build(build)


def extract(path):
    r=mpyq.MPQArchive(str(path))
    version=versions.latest().decode_replay_header(r.header['user_data_header']['content'])['m_version']['m_baseBuild']
    units={}; deaths=[]
    for event in schema(version).decode_replay_tracker_events(r.read_file('replay.tracker.events')):
        name=event['_event'].split('.')[-1]
        if name=='SUnitBornEvent':
            tag=(event['m_unitTagIndex'],event['m_unitTagRecycle'])
            units[tag]=(event['m_controlPlayerId'],event['m_unitTypeName'].decode())
        if name=='SUnitDiedEvent':
            tag=(event['m_unitTagIndex'],event['m_unitTagRecycle'])
            victim=units[tag];killer=units.get((event['m_killerUnitTagIndex'],event['m_killerUnitTagRecycle']))
            deaths.append(dict(loop=event['_gameloop'],side=victim[0],type=victim[1],killer_type=killer[1] if killer else None))
    own=sorted(d['loop'] for d in deaths if d['side']==1); enemy=sorted(d['loop'] for d in deaths if d['side']==2)
    first_own=own[0] if own else float('inf');first_enemy=enemy[0] if enemy else float('inf')
    order='enemy_first' if first_enemy<first_own else 'ally_first' if first_own<first_enemy else 'simultaneous' if own else 'none'
    cnt=Counter()
    for d in deaths:cnt[d['side'],d['loop']]+=1
    enemy_loss=ally_loss=0;largest_lead=0;worst_deficit=0
    for l in sorted(set(own+enemy)):
        ally_loss+=cnt[1,l];enemy_loss+=cnt[2,l]
        largest_lead=max(largest_lead,enemy_loss-ally_loss)
        worst_deficit=max(worst_deficit,ally_loss-enemy_loss)
    by_loop=Counter()
    for d in deaths:
        if d['type']!='Medivac':by_loop[d['loop']]+=1 if d['side']==2 else -1
    ground_lead=peak_ground_lead=0
    for loop in sorted(by_loop):
        ground_lead+=by_loop[loop];peak_ground_lead=max(peak_ground_lead,ground_lead)
    return dict(largest_ground_lead=peak_ground_lead,order=order,first_ally_loop=own[0] if own else None,first_enemy_loop=enemy[0] if enemy else None,largest_headcount_lead=largest_lead,worst_headcount_deficit=worst_deficit,events=deaths,own_deaths=len(own),enemy_deaths=len(enemy))


if __name__=='__main__':
    rows=read(HERE/'episodes.json');details={}
    for r in rows:
        p=ART/r['file']
        deaths=extract(p/'episode.SC2Replay')
        info=read(p/'result.json')['info']
        assert deaths['own_deaths']==info['dead_allies'] and deaths['enemy_deaths']==info['dead_enemies'],r
        details[r['seed']]=deaths
    dump('replay_deaths.json',details)
    for g in ['current','older_formal','development']:
        for out in ['loss','win']:
            v=[details[r['seed']] for r in rows if r['group']==g and r['outcome']==out]
            print(g,out,len(v),Counter(x['order'] for x in v),'ever led',sum(x['largest_headcount_lead']>0 for x in v),'ever behind',sum(x['worst_headcount_deficit']>0 for x in v))
