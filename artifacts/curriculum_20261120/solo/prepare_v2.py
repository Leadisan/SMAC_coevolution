import gzip
import sys
from collections import Counter, defaultdict
from run_solo import ART,HERE,HIST,ROOT,read,write,sha
sys.path.insert(0,str(ROOT/'SMAC_skills/sc2_skill_adapter'))
from bridge.scenarios import generate_manifest,validate_manifest

if __name__=='__main__':
    args=read(HIST/'manifests/D1.json')['env_args']
    fresh2=generate_manifest(args,96,140630000);validate_manifest(fresh2)
    write(HERE/'fresh2.json',fresh2)
    reserve=generate_manifest(args,180,140640000);validate_manifest(reserve)
    def suitable(ep):
        names=set(ep['episode_config']['team_gen']['ally_team'])
        return names=={'zealot','stalker'}
    targeted=[ep for ep in reserve['episodes'] if suitable(ep)][:64]
    assert len(targeted)==64
    write(HERE/'target2.json',dict(env_args=args,source_seed=140640000,episodes=targeted))
    roots=[(ART/'team_opt_20261119/eval',k) for k in ('D1','D2','C')]+[(ART/'team_tactics_20261119/eval','dev')]
    cases=[]
    for base,split in roots:
        m=read(base/f'manifests/{split}.json')
        for record in sorted((base/f'games/{split}/split_muster').glob('*/completion.json')):
            directory=record.parent/str(read(record)['attempt'])
            hist=read(directory/'result.json')
            episode=hist['episode']
            with gzip.open(directory/'trace.jsonl.gz','rt') as source:
                for line in source:
                    r=__import__('json').loads(line);u=r['allies'];v=r['visible_enemies']
                    if len(u)==len(v)==1 and next(iter(u.values()))[0]==74 and next(iter(v.values()))[0]==73:
                        idx=int(record.parent.name)-1
                        assert m['episodes'][idx]['sc2_seed']==episode['sc2_seed']
                        cases.append((m['episodes'][idx],dict(origin=str(directory.relative_to(ROOT)),first_step=r['step'],outcome=episode['outcome'])))
                        break
    first=read(HERE/'fresh.json')
    for idx in (23,52):
        ep=first['episodes'][idx];old=read(HERE/f'games/fresh/{idx:03}/baseline/result.json')
        w=next(w for w in old['windows'] if w['obs'] and w['obs']['pair']=='74-73')
        cases.append((ep,dict(origin=f'first independent diagnostic {idx}',first_step=w['t'],outcome=old['outcome'])))
    assert len({ep['sc2_seed'] for ep,_ in cases})==len(cases)
    write(HERE/'extra.json',dict(env_args=args,episodes=[ep for ep,_ in cases],sources=[c for _,c in cases]))
    counts=Counter()
    for case in read(HERE/'protocol.json')['dev']:
        names={'Colossus':4,'Zealot':73,'Stalker':74}
        counts[f"{names[case['own']]}-{names[case['enemy']]}"]+=1
    write(HERE/'revision_protocol.json',dict(base_model_sha=sha(HERE/'learned_model.json'),dev_pair_episode_counts=counts,
        support_gate='Enable original learned contact model only for pairs with at least 3 independent development endgames.',
        special_tests=['chase','shoot','space1.5','space2.5','space3.5'],
        fit='Choose the cooldown movement radius with no lower win count than incumbent in the seven development games, at least 2 games showing better four-step exchange or extra wins versus shoot; then higher won games, lower own HP loss to first attack regained, then simpler small radius. Unsupported specialty returns incumbent. New test includes the unchanged public selector at all eligible windows.',
        fresh2_sha=sha(HERE/'fresh2.json'),targeted_sha=sha(HERE/'target2.json'),
        test='96 new standard-distribution full games plus 64 unseen no-Colossus mixed-roster scenes, sampled by initial lineup only. Test each separately. No revisions using either group.'))
    print('extra',len(cases),'counts',counts,'fresh',96,'targeted',64)
