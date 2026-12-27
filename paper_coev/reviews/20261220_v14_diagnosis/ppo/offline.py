"""Read-only CPU forensic replay. Run from the repository root, no environment launches."""
import os
os.environ.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
import json
from pathlib import Path
from collections import Counter
from hashlib import sha256

import numpy as np
import torch
from paper_coev.coev_v14 import archive, arena, policy, train, contracts
from paper_coev.protocol import digest
from paper_coev.coev_v5.ledger_env import read_journal

HERE=Path(__file__).resolve().parent
JOBS=Path("paper_coev/runs/bicoskill_v14_1m_s7100/jobs")
def read(p):
    return json.loads(p.read_text())
def save(p,data):
    p.write_text(json.dumps(data,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+'\n')
def sha(p):
    return sha256(Path(p).read_bytes()).hexdigest()
def jobs(snapshot, pattern):
    p=HERE/snapshot
    if not p.exists():
        save(p,{q.parent.name:sha(q) for q in JOBS.glob(pattern+'/ok.json')})
    for tag,old in sorted(read(p).items()):
        assert '_test_' not in tag and ('_train_2_' in tag or '_dev_pilot2_128_' in tag)
        d=JOBS/tag
        assert old==sha(d/'ok.json')
        job=read(d/'job.json')
        assert job['tag']==tag and job['kind'] in ('dev','train')
        assert read(d/'ok.json')==dict(code=0,sha=sha(d/'result.json'),job=digest(job))
        rec=read(d/'result.json')
        assert rec['job_sha']==digest(job) and rec['steps'].get('test_eval',0)==0
        yield tag,job,rec

def summarize(r):
    a=r['stats']
    ledger=Counter()
    files=list(Path(r['journal']).glob('worker_*.steps'))
    assert len(files)==8
    for p in files: ledger.update(read_journal(p))
    assert ledger==Counter(skill_train=a['steps']) and a['agents']==a['active'] and r['old_unchanged']
    assert all(sha(q['ckpt'])==q['sha'] for q in r['snapshots'].values())
    assert r['initial_net']!=r['final_net'] and not a['inactive']
    archive.validate_archive(r)
    history=[h['last'] for h in r['history']]
    return dict(steps=a['steps'],agents=a['agents'],frames=a['frames'],updates=a['updates'],episodes=a['episodes'],
                active_episodes=a['active_episodes'],shaping=r['shaping'],abs_shaping=r['abs_shaping'],
                native_scaled=r['native_scaled'], skip_norm=r['skip_norm'],net_norm=r['net_norm'],
                kl_sparse=[q['kl'] for q in history if 'kl' in q],
                critic_sparse=[q['critic'] for q in history if 'critic' in q])

def coord(f):
    obs=np.asarray(f['public_obs'],np.float32)
    av=((np.asarray(f['avail'])[:,None]>>np.arange(11))&1).astype(np.float32)
    assert f['obs']==arena.fingerprint(obs,av)
    return obs,av

def frozen(snap):
    actor=policy.Option().eval()
    actor.load_state_dict(torch.load(snap['ckpt'],map_location='cpu',weights_only=True))
    return actor

@torch.no_grad()
def replay(job,r):
    """Teacher-force observed past actions. Never run hypothetical successor states."""
    k=job['learner']
    task=job['lib'][k]['task']
    w=task['reward']
    base,others=arena.load_actors(job['base'],{i:q for i,q in job['lib'].items() if i!=k},'cpu')
    early,late=[frozen(r['snapshots'][q]) for q in ('early','late')]
    assert train.net_hash(late.state_dict())==r['final_net']
    env=arena.Engine(job['plan'],job['lib'],base,{**others,k:late},1,'cpu',training=k)
    eps=[q['i'] for q in r['archive']['episodes'] if q['win'] is not None and k in q['entries']]
    indices=sorted({eps[len(eps)*i//8] for i in (1,3,5,7)})
    count=Counter()
    xs=[]; priors=[]; actions=[]; credits=[]
    for i in indices:
        rows=archive.read_episode(r,i,include_obs=True)
        ent=r['archive']['episodes'][i]
        o,av=coord(rows[0])
        env.reset_env(0,o,av)
        for t,(f,n) in enumerate(zip(rows,rows[1:])):
            no,nav=coord(n)
            a=np.asarray(f['commands'],int)
            assert (av[np.arange(5),a]>.5).all()
            env.act(o[None],av[None],[0],False)
            s,groups,_=env.previous[0]
            x,p,m,*_=env.batch
            expected=np.array([role==k for role in f['roles']])
            assert np.array_equal(expected,m[0].numpy())
            assert np.array_equal(s['last'],rows[t-1]['commands'] if t else [0]*5)
            count['replayed_frames']+=1
            # Use observed history for scheduler, role clocks and GRU. The sampled
            # alternative from Engine.act never enters the dataset.
            env.route[0].last=a.copy()
            env.la[0]=torch.nn.functional.one_hot(torch.as_tensor(a),11).float()
            o,av=no,nav
            if not expected.any():continue
            assert s['meta']['targets']==f['meta']['targets']
            nxt=train.successor(no,nav)
            cr=contracts.credit(s,nxt,expected,a,k,task)
            assert np.allclose(cr,f['credit'],atol=1e-6)
            progress=(r['prior_steps']+((ent['start']+8*t)//1024)*1024)/(train.STEPS[1]-train.PILOT)
            assert np.isclose(f['shaping'],.34*(1-.75*progress)*cr[expected].mean(),atol=1e-6)
            count['credit_frames']+=1
            count['nonzero_shaping_frames']+=int(abs(f['shaping'])>1e-7)
            xs.append(x[0,expected]);priors.append(p[0,expected]);actions.append(torch.tensor(a[expected]))
            credits.extend(cr[expected])
            drop=(s['enemy_hp']-nxt['enemy_hp']).clip(0,1)*(s['visible']&nxt['visible'])
            cmds=np.bincount(a,minlength=11)[6:]
            count['visible_drop_target_events']+=int((drop>1e-6).sum())
            count['no_same_command_drop']+=int(((drop>1e-6)&(cmds==0)).sum())
            for j in np.flatnonzero(expected):
                if a[j]>=6:
                    goal=a[j]-6
                    count['same_target_command']+=1
                    count['any_drop']+=int(drop[goal]>1e-6)
                    count['ambiguous_drop']+=int(drop[goal]>1e-6 and cmds[goal]>1)
                    count['target_unseen_next']+=int(not nxt['visible'][goal])
                    if w['focus'] or w['trade']:
                        count['attack_weighted']+=1
                        count['attack_weighted_pays']+=int(drop[goal]>1e-6 and (w['trade']>0 or s['goal'][j]==goal))
                count['ready']+=int(s['can_attack'][j])
                count['other_loss']+=int(np.any((s['vit']-nxt['vit'])[np.arange(5)!=j]>1e-6))
    x,p,a=map(torch.cat,[xs,priors,actions])
    credit=np.asarray(credits)
    ready=(p[:,6:]>-1e8).any(-1)
    count['zero_credit']=int((abs(credit)<1e-7).sum())
    count['clipped_credit']=int((abs(credit)>=1.5).sum())
    count['n']=len(x)
    count['real_attack_ready']=int(((a>=6)&ready).sum())
    a0=p.argmax(-1)
    count['sample_off_base']=int((a!=a0).sum())
    logits=late(x,p)
    for name,z in [('neutral',p),('early',early(x,p)),('late',logits)]:
        probs=z.softmax(-1)
        assert torch.equal(probs[p<-1e8],torch.zeros_like(probs[p<-1e8]))
        greedy=z.argmax(-1)
        count[name+'_off_base']=int((greedy!=a0).sum())
        count[name+'_entropy_sum']=float(torch.distributions.Categorical(logits=z).entropy().sum())
        count[name+'_expected_nongreedy']=float((1.-probs.max(-1).values).sum())
        count[name+'_greedy_attack']=int((greedy>=6).sum())
        count[name+'_sample_attack_sum']=float(probs[:,6:].sum())
        count[name+'_attack_to_other']=int(((a0>=6)&(greedy<6)).sum())
        count[name+'_other_to_attack']=int(((a0<6)&(greedy>=6)).sum())
        count[name+'_retarget']=int(((a0>=6)&(greedy>=6)&(greedy!=a0)).sum())
    # Fixed-input sensitivity probes, no claim of counterfactual native return.
    for idx in (40,52,56):
        masked=x.clone()
        masked[...,idx:]=0
        count['no_'+str(idx)+'_to_63_changed']=int((late(masked,p).argmax(-1)!=logits.argmax(-1)).sum())
    return dict(samples=indices,counts=dict(count))

if __name__=='__main__':
    torch.set_num_threads(1)
    torch.manual_seed(987)
    out={}
    for tag,j,r in jobs('train_manifest.json','s*_train_2_*'):
        row=dict(phase=j['phase'],seed=j['seed'],metric=j['lib']['2']['task']['metric'],
                 name=j['lib']['2']['task']['name'],reward=j['lib']['2']['task']['reward'],
                 warm=any(q['skill']=='1' for q in j['plan']),summary=summarize(r))
        row.update(replay(j,r))
        out[tag]=row
        if len(out)%8==0:print('completed',len(out),flush=True)
    save(HERE/'train.json',out)

