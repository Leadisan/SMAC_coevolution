"""Stop on fixed-prefix public opportunity coverage, with outcome-blind collection."""
from concurrent.futures import ProcessPoolExecutor
import os
import sys
import glm_duel
from contact_v2 import ContactV2
from run_solo import HERE,ROOT,HIST,read,write,sha,job
from solo_skill import SoloSkill


def prepare():
    sys.path.insert(0,str(ROOT/'SMAC_skills/sc2_skill_adapter'))
    from bridge.scenarios import generate_manifest,validate_manifest
    args=read(HIST/'manifests/D1.json')['env_args']
    m=generate_manifest(args,6000,140650000);validate_manifest(m)
    good=[]
    used=set()
    for ep in m['episodes']:
        team=ep['episode_config']['team_gen']['ally_team']
        if set(team)=={'stalker','zealot'} and team.count('stalker') in (1,2):
            # Team hashes include varying native scene IDs; independently check SC2 seed uniqueness.
            assert ep['sc2_seed'] not in used;used.add(ep['sc2_seed'])
            good.append(ep)
            if len(good)==768:break
    assert len(good)==768
    write(HERE/'coverage3.json',dict(env_args=args,episodes=good))
    write(HERE/'coverage_protocol.json',dict(manifest=sha(HERE/'coverage3.json'),
        native_enrolled_policy=sha(HERE/'contact_v2.py'),parameters=sha(HERE/'special_frozen.json'),
        target_n=24,cap=768,block_size=14,
        selection='Enumerate the fixed generated seeds in order, prefiltered solely by mirrored starting lineup of 1 or 2 stalkers plus 3 or 4 zealots. First each-game public observation with one living stalker, one visible zealot, own cooldown >8, distance <=3.5. Count a true opportunity if both native living rosters have size one at that same first trigger; retain all initially hidden-second-enemy opportunities too. Stop at the first 24 true opportunities or 768 openings. A final incomplete block can have overhead; excess results cannot enter analyses. No outcome or alternative actions used in selection.',
        interventions='Up to and including the observation at the eligible prefix all arms use identical split_muster; from that decision compare continuation, a maintained attack command until a shot, and the frozen learned space3.5 policy. Operators see only the public snapshot. Include every selected scene, unchanged alternatives, missed fire and replay-verified enemy shots.'))
    print('candidate pool',len(good),flush=True)


def earliest(windows):
    for w in windows:
        o=w['obs']
        if o and o['pair']=='74-73' and o['cd']>8 and o['distance']<=3.5:
            return dict(t=w['t'],actual=w['actual_living'],cd=o['cd'],distance=o['distance'])
    return None


class Matched:
    def __init__(self,selection):
        self.last=None
        self.active=ContactV2(selection)
        self.base=SoloSkill({'*':'baseline'})
        self.anchor=int(os.environ.get('SOLO_BRANCH_AT','1'))
        self.observation=None

    def act(self,payload,base_actions):
        t=1+(payload['state']['game_loop']-2)//8
        executor=self.active if t>=self.anchor else self.base
        orders=executor.act(payload,base_actions)
        self.observation=executor.observation
        return orders


def branch(task):
    stage,i,arm,step=task
    os.environ['SOLO_BRANCH_AT']=str(step)
    return job((stage,i,arm))


def screen():
    p=read(HERE/'coverage_protocol.json')
    assert sha(HERE/'coverage3.json')==p['manifest'] and sha(HERE/'special_frozen.json')==p['parameters']
    glm_duel.GlmDuel=ContactV2
    subset=[]
    novel=0
    with ProcessPoolExecutor(max_workers=p['block_size']) as workers:
        for offset in range(0,p['cap'],p['block_size']):
            actual=min(offset+p['block_size'],p['cap'])
            list(workers.map(job,[('coverage3',i,'baseline') for i in range(offset,actual)]))
            for i in range(offset,actual):
                source=read(HERE/f'games/coverage3/{i:03}/baseline/result.json')
                at=earliest(source['windows'])
                if at:
                    subset.append(dict(idx=i,seed=source['seed'],**at))
                    novel+=int(at['actual']==[1,1])
                if novel==p['target_n'] or i+1==p['cap']:
                    write(HERE/'coverage_selected.json',dict(screened=i+1,physically_simulated=actual,
                         target=novel,public_cases=subset,stop='support_target' if novel==p['target_n'] else 'fixed_cap'))
                    print('selected',i+1,actual,novel,len(subset),flush=True);return
            print('screened',actual,'true',novel,'public',len(subset),flush=True)


def trial():
    spec=read(HERE/'coverage_selected.json')
    glm_duel.GlmDuel=Matched
    tasks=[('coverage3',s['idx'],mode,s['t']) for s in spec['public_cases'] for mode in ('shoot','space3.5')]
    with ProcessPoolExecutor(max_workers=10) as pool:list(pool.map(branch,tasks))
    print('paired',len(tasks),flush=True)


if __name__=='__main__':
    os.environ.update(SC2PATH=str(ROOT/'StarCraftII'),OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',
                      MKL_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    {'prepare':prepare,'screen':screen,'trial':trial}[sys.argv[1]]()
