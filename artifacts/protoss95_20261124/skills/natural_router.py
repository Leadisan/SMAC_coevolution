"""Independent natural 144-game test: run all newly routed openings and audit unchanged routing."""
import gzip,json,math,sys
from collections import Counter
from pathlib import Path
import develop as dev
from confirm_region import paired,write_once
from bridge.config import digest
from bridge.scenarios import validate_manifest
import tactic_router as routing
HERE=Path(__file__).resolve().parent
TR=HERE.parent/'trials';D=HERE/'development';NAME='router_validation'
def read(path):return json.loads(path.read_text())
def trajectory(p):
    with gzip.open(p/'1/trace.jsonl.gz','rt') as f:return list(map(json.loads,f))
def first(p):
    with gzip.open(p/'1/trace.jsonl.gz','rt') as f:return json.loads(next(f))
def init():
    dev.setup(['tactic_router'])
    all_cases=[];selected=[];phase_mans={};audit=Counter()
    for k in ['validbig1','validbig2','validbig3']:
        m=read(TR/'manifests'/f'{k}.json');phase_mans[k]=m['sha256']
        for i,e in enumerate(m['episodes'],1):
            key=f'{i:03}';root=TR/'games'/k
            sources=[q for q in [root/a/key for a in ['giant_cover_switch','shot_history_safe','guarded_model','forward_model','region_guard']] if (q/'1/trace.jsonl.gz').is_file()]
            if not sources:raise SystemExit('waiting for first frame '+k+key)
            f=first(sources[0]);us=[(u[0],u[1]) for u in f['allies'].values()]
            branch=routing.choose(us)
            perform=branch=='isolated_meet' or audit[k,branch]<2
            if branch!='isolated_meet' and perform:audit[k,branch]+=1
            case={'stage':k,'index':i,'seed':e['sc2_seed'],'branch':branch}
            if perform:
                case['local_index']=len(selected)+1
                selected.append(dict(e,index=len(selected)))
            all_cases.append(case)
    body={'version':1,'seed':295900001,'env_args':m['env_args'],'episodes':selected}
    cohort=dict(body,sha256=digest(body));validate_manifest(cohort);write_once(dev.n.manifest(NAME),cohort)
    protocol=dict(n=144,underlying_manifests=phase_mans,arms={'tactic_router':dev.n.sha(dev.n.arm_path('tactic_router'))},selected_games=len(selected),
                  composition=dict(Counter(x['branch'] for x in all_cases)),local_manifest=cohort['sha256'],cases=all_cases,
                  input='First native frame only, before viewing validation outcomes. All changed routes run, plus first two unchanged per route and seed batch.',
                  criterion='Natural 144; if 133 or more wins and above original four-step challenger, send to fresh whole-game 300 confirmation.')
    write_once(D/'router_144_protocol.json',protocol);print(protocol['composition'],len(selected))
def report():
    p=read(D/'router_144_protocol.json');rows=[];total_parity=0;coverage=Counter()
    for case in p['cases']:
        stage=case['stage'];i=case['index'];ref=TR/'games'/stage
        sources={a:ref/a/f'{i:03}' for a in ['region_guard','guarded_model','giant_cover_switch','forward_model']}
        if not all((f/'complete.json').is_file() for f in sources.values()):continue
        if 'local_index' in case and not (dev.n.home(NAME,'tactic_router',case['local_index'])/'complete.json').is_file():continue
        info={a:read(f/'1/result.json')['episode'] for a,f in sources.items()}
        hashes={v['initial_state_sha256'] for v in info.values()};assert len(hashes)==1
        row={a:v['outcome'] for a,v in info.items()};row.update(case)
        rf=first(sources['region_guard']);declared=rf['tactic']['opening_option']
        expected='glm_contact4' if case['branch']=='glm_contact4' else 'guarded_model'
        assert declared==expected
        if 'local_index' in case:
            local=dev.n.home(NAME,'tactic_router',case['local_index']);nr=read(local/'1/result.json')['episode']
            assert nr['initial_state_sha256'] in hashes and nr['sc2_seed']==case['seed']
            ft=trajectory(local);assert ft[0]['tactic']['role_policy']==case['branch']
            row['tactic_router']=nr['outcome']
            if case['branch']!='isolated_meet':
                bt=trajectory(sources['region_guard']);assert len(ft)==len(bt) and nr['outcome']==row['region_guard']
                for f,g in zip(ft,bt):
                    assert all(f[a]==g[a] for a in ['actions','allies','visible_enemies','masks'])
                total_parity+=len(ft)
            coverage['native_runs']+=1
        else:
            assert declared==case['branch']
            row['tactic_router']=row['region_guard'];coverage['same_frozen_subpolicy']+=1
        rows.append(row)
    comparisons={a:paired(rows,a,'tactic_router') for a in ['region_guard','guarded_model','giant_cover_switch','forward_model']}
    out={'complete':len(rows)==144,'mode':'native new branches and native source traces for syntactically identical unchanged branch','completed_pairs':len(rows),'coverage':dict(coverage),'audited_equal_actions_states_decisions':total_parity,'comparisons':comparisons,'rows':rows}
    outpath=D/'router_144_results.json';tmp=outpath.with_suffix('.tmp');tmp.write_text(json.dumps(out));tmp.replace(outpath);print({a:val for a,val in comparisons.items()},dict(coverage),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='init':init()
    elif sys.argv[1]=='run':
        protocol=read(D/'router_144_protocol.json')
        dev.run(NAME,['tactic_router'],1,protocol['selected_games'],5);report()
    else:report()
