"""Frozen 2x2 paired evaluation; no environment execution or model training."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from rl_v4.paths import output_path
from rl_v4.option_analysis import load_evaluations,align_arms,paired_summary,bootstrap_ci,wilson

ARMS=('K0P0','K1P0','K0P1','K1P1')
CONTRASTS=dict(lower_at_P0=('K0P0','K1P0'),lower_at_P1=('K0P1','K1P1'),
               upper_at_K0=('K0P0','K0P1'),upper_at_K1=('K1P0','K1P1'))


def _validate_factorization(arms,keys):
    for key in keys:
        m={name:arm[key].metadata for name,arm in arms.items()}
        for name in ARMS:
            if m[name]['library']!=name[:2]:raise ValueError('arm/library identity mismatch')
        for a,b in (('K0P0','K1P0'),('K0P1','K1P1')):
            if m[a]['schedule_sha256']!=m[b]['schedule_sha256']:
                raise ValueError('same P must compile identically in both libraries')
        for a,b in (('K0P0','K0P1'),('K1P0','K1P1')):
            for field in ('library_sha256','model_sha256','num_latents','initial_latent_z'):
                if m[a][field]!=m[b][field]:raise ValueError('same K must use identical frozen weights/library')
        if 'K1P1_stale' in m:
            for field in ('library','library_sha256','model_sha256','num_latents','initial_latent_z'):
                if m['K1P1'][field]!=m['K1P1_stale'][field]:
                    raise ValueError('feedback ablation changed the low-level library')


def _check_one_feedback_audit(grounded,stale,arms,keys):
    if not isinstance(grounded,dict) or not isinstance(stale,dict):
        raise ValueError('feedback ablation requires grounded/stale upper proposal audits')
    for audit,mode in ((grounded,'grounded'),(stale,'stale')):
        if (audit.get('mode')!=mode or audit.get('coevolution_mechanism')!=
                'system_context_and_schedule_update_frozen_llm'):
            raise ValueError('invalid feedback ablation provenance')
    for field in ('proposal_budget','gap_summary_sha256','p0_schedule_sha256','prompt_template_sha256','llm_config'):
        if field not in grounded or grounded[field]!=stale.get(field):
            raise ValueError('feedback ablation protocol mismatch: '+field)
    if not grounded['llm_config']:
        raise ValueError('feedback ablation needs declared matching frozen LLM configuration')
    if grounded.get('input_card_sha256')==stale.get('input_card_sha256'):
        raise ValueError('grounded/stale evidence did not differ')
    card=grounded.get('card_provenance')
    if not isinstance(card,dict) or card.get('evidence_role')!='development' or card.get('target_slot')!='bane_response':
        raise ValueError('feedback ablation lacks grounded capability provenance')
    if stale.get('card_provenance') is not None:
        raise ValueError('stale treatment must not include learned capability provenance')
    for key in keys:
        old,new=arms['K0P0'][key].metadata,arms['K1P0'][key].metadata
        for audit in (grounded,stale):
            if audit['p0_schedule_sha256']!=old['schedule_sha256']:
                raise ValueError('upper audit P0 differs from evaluated K0P0')
        for field in ('training_seed','source_sha256','expert_sha256','schedule_sha256'):
            if card.get(field)!=new[field]:
                raise ValueError('capability card differs from evaluated baseline: '+field)
        for library,meta in (('K0',old),('K1',new)):
            for field in ('library_sha256','model_sha256','num_latents','initial_latent_z'):
                if card.get(library+'_'+field)!=meta[field]:
                    raise ValueError('capability card differs from evaluated '+library+': '+field)
    for audit,name in ((grounded,'K1P1'),(stale,'K1P1_stale')):
        accepted=set(audit.get('compiled_schedule_sha256',[]))
        if any(arms[name][key].metadata['schedule_sha256'] not in accepted for key in keys):
            raise ValueError('evaluated scheduler absent from audited proposal set')
    return dict(checked=True,grounded_prompt_sha256=grounded['prompt_sha256'],
                stale_prompt_sha256=stale['prompt_sha256'],proposal_budget=grounded['proposal_budget'])


def _check_feedback_audits(grounded,stale,arms,keys):
    """Pair audit lists in supplied order, then bind each to its card's RL seed."""
    if grounded is None or stale is None:
        raise ValueError('feedback ablation requires grounded/stale upper proposal audits')
    grounds=[grounded] if isinstance(grounded,dict) else grounded
    stales=[stale] if isinstance(stale,dict) else stale
    seeds={key[0] for key in keys}
    if (not isinstance(grounds,list) or not isinstance(stales,list)
            or len(grounds)!=len(stales) or len(grounds)!=len(seeds)):
        raise ValueError('one paired grounded/stale audit is required per training seed')
    checked={}
    for ground,old in zip(grounds,stales):
        if not isinstance(ground,dict) or not isinstance(old,dict):raise ValueError('invalid upper proposal audit')
        s=(ground.get('card_provenance') or {}).get('training_seed')
        if type(s) is not int or s not in seeds or s in checked:
            raise ValueError('missing/duplicate/unexpected capability training seed')
        checked[s]=_check_one_feedback_audit(ground,old,arms,[key for key in keys if key[0]==s])
    return dict(checked=True,training_seeds=sorted(checked),
                per_training_seed={str(s):audit for s,audit in sorted(checked.items())},
                pairing='grounded/stale audit lists zipped, then matched to capability training_seed')


def _subset_summary(arms,keys,seed,repeats):
    wins={name:np.asarray([arm[k].won for k in keys],bool) for name,arm in arms.items()}
    rates={name:dict(n=len(keys),wins=int(w.sum()),win_rate=float(w.mean()) if len(w) else None,
                     wilson95=wilson(int(w.sum()),len(w))) for name,w in wins.items()}
    comparisons={name:paired_summary(wins[a],wins[b],seed,repeats) for name,(a,b) in CONTRASTS.items()}
    interaction=(wins['K1P1'].astype(float)-wins['K1P0'])-(wins['K0P1'].astype(float)-wins['K0P0'])
    out=dict(n=len(keys),arms=rates,comparisons=comparisons,
             interaction=dict(value=float(interaction.mean()) if len(interaction) else None,
                              bootstrap95=bootstrap_ci(interaction,seed,repeats),
                              formula='(K1P1-K1P0)-(K0P1-K0P0)',unit='paired_whole_game'))
    if 'K1P1_stale' in wins:
        out['feedback_ablation']=paired_summary(wins['K1P1_stale'],wins['K1P1'],seed,repeats)
    return out


def _multiseed_summary(arms,keys,seed,repeats):
    """Equal seed weighting; crossed seed/opening bootstrap when panels align.

    We do not present a pooled McNemar p over repeated openings across training
    seeds. The exact tests are reported separately for each independent seed.
    """
    seeds=sorted({k[0] for k in keys})
    groups={s:sorted(k for k in keys if k[0]==s) for s in seeds}
    groups={s:g for s,g in groups.items() if g}
    if not groups:return dict(training_seeds=0,means={},interaction_bootstrap95=None)
    seeds=list(groups);common=len({tuple(k[1] for k in groups[s]) for s in seeds})==1
    def vector(s,indices):
        chosen=[groups[s][i] for i in indices]
        w={name:np.mean([arm[k].won for k in chosen]) for name,arm in arms.items()}
        x={name:float(value) for name,value in w.items()}
        x['interaction']=(w['K1P1']-w['K1P0'])-(w['K0P1']-w['K0P0'])
        for name,(a,b) in CONTRASTS.items():x[name]=float(w[b]-w[a])
        if 'K1P1_stale' in w:x['feedback_ablation']=float(w['K1P1']-w['K1P1_stale'])
        return x
    observed=[vector(s,range(len(groups[s]))) for s in seeds]
    means={name:float(np.mean([v[name] for v in observed])) for name in observed[0]}
    std={name:float(np.std([v[name] for v in observed],ddof=1)) if len(seeds)>1 else None for name in means}
    rng=np.random.default_rng(seed);samples={name:[] for name in means}
    for _ in range(repeats):
        selected=rng.choice(seeds,size=len(seeds),replace=True)
        common_indices=rng.integers(len(groups[seeds[0]]),size=len(groups[seeds[0]])) if common else None
        values=[vector(int(s),common_indices if common else rng.integers(len(groups[int(s)]),size=len(groups[int(s)])))
                for s in selected]
        for name in samples:samples[name].append(float(np.mean([v[name] for v in values])))
    return dict(training_seeds=len(seeds),seed_ids=seeds,means=means,between_seed_sample_std=std,
                bootstrap95={name:np.quantile(v,[.025,.975]).tolist() for name,v in samples.items()},
                bootstrap_unit='crossed_training_seed_and_shared_opening' if common else 'training_seed_then_opening',
                exact_tests='per training seed only; no pooled test treating seed replicas as independent games')


def evaluate_cross(arms,seed=17,bootstrap_samples=2000,grounded_audit=None,stale_audit=None):
    if not set(ARMS)<=set(arms) or set(arms)-set((*ARMS,'K1P1_stale')):
        raise ValueError('need exactly the four crossed arms and optional K1P1_stale')
    keys=align_arms(arms);_validate_factorization(arms,keys)
    feedback=None
    if 'K1P1_stale' in arms:feedback=_check_feedback_audits(grounded_audit,stale_audit,arms,keys)
    subsets=dict(all_natural=keys,
                 has_baneling=[k for k in keys if arms['K0P0'][k].metadata['opening_cell'].endswith('|has_baneling')],
                 triggered_under_P0_K0=[k for k in keys if arms['K0P0'][k].windows])
    per_seed={};aggregate={}
    for subset,chosen in subsets.items():
        per_seed[subset]={str(s):_subset_summary(arms,[k for k in chosen if k[0]==s],seed,bootstrap_samples)
                          for s in sorted({k[0] for k in keys})}
        aggregate[subset]=_multiseed_summary(arms,chosen,seed,bootstrap_samples)
    return dict(schema='option-closed-loop-evaluation-v1',per_training_seed=per_seed,
        aggregate_equal_seed_weight=aggregate,feedback_protocol=feedback,
        subsets='has_baneling uses public initial roster; triggered uses frozen K0P0 windows, not candidate success',
        paired_identity_fields=['training_seed','sc2_seed','scenario_sha256','initial_state_sha256',
                                'manifest_sha256','expert_sha256','source_sha256','opening_cell'],
        arms={name:dict(episodes=len(rows),schedules=sorted({ep.metadata['schedule_sha256'] for ep in rows.values()}),
                       libraries=sorted({ep.metadata['library_sha256'] for ep in rows.values()})) for name,rows in arms.items()},
        limitations=['Only independent frozen confirmation panels support confirmatory claims.',
                     'One training seed has no measured between-training-seed variability.',
                     'Positive interaction is not assumed; bootstrap intervals may include zero.',
                     'Feedback metadata audits equal declared budgets, not undocumented external prompt iterations.'])


def markdown(report):
    text=['# 上下层交叉复测','',report['subsets'],'']
    for subset,seeds in report['per_training_seed'].items():
        text+=[f'## {subset}','','| 训练种子 | K0P0 | K1P0 | K0P1 | K1P1 | 交互差 |','| --- | --- | --- | --- | --- | --- |']
        for seed,row in seeds.items():
            vals=[f"{row['arms'][a]['wins']}/{row['n']}" for a in ARMS]
            text.append('| '+ ' | '.join([seed,*vals,str(row['interaction']['value'])])+' |')
        text+=['','```json',json.dumps(seeds,ensure_ascii=False,indent=2),'```','']
    text+=['## 多训练种子汇总','','```json',json.dumps(report['aggregate_equal_seed_weight'],ensure_ascii=False,indent=2),'```']
    return '\n'.join(text)+'\n'


def main(args=None):
    p=argparse.ArgumentParser(description=__doc__)
    for name in ARMS:p.add_argument('--'+name.lower(),action='append',required=True)
    p.add_argument('--k1p1-stale',action='append')
    p.add_argument('--grounded-audit',action='append',help='One per RL seed, paired in order with --stale-audit')
    p.add_argument('--stale-audit',action='append',help='One per RL seed, paired in order with --grounded-audit')
    p.add_argument('--output',required=True);p.add_argument('--seed',type=int,default=17)
    p.add_argument('--bootstrap-samples',type=int,default=2000)
    cfg=p.parse_args(args)
    if cfg.bootstrap_samples<100:p.error('at least 100 bootstrap samples required')
    arms={name:load_evaluations(getattr(cfg,name.lower())) for name in ARMS}
    if cfg.k1p1_stale:arms['K1P1_stale']=load_evaluations(cfg.k1p1_stale)
    report=evaluate_cross(arms,cfg.seed,cfg.bootstrap_samples,
                [json.loads(Path(path).read_text()) for path in cfg.grounded_audit] if cfg.grounded_audit else None,
                [json.loads(Path(path).read_text()) for path in cfg.stale_audit] if cfg.stale_audit else None)
    folder=output_path(cfg.output);folder.mkdir(parents=True,exist_ok=False)
    (folder/'closed_loop_eval.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    (folder/'closed_loop_eval.md').write_text(markdown(report))
    print(json.dumps(dict(output=str(folder),training_seeds=len(report['per_training_seed']['all_natural']))))
    return report


if __name__=='__main__':main()
