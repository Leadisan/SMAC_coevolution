"""Grounded option capability cards from paired development evaluations.

The card is evidence for a proposal, never an automatic library admission.
No causal attribution of an explosion is inferred from simultaneous HP loss.
"""
import argparse
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from rl_v4.paths import output_path
from rl_v4.option_analysis import (load_evaluations,align_arms,paired_summary,first_entry,
    assert_common_entry,aggregate_metrics,observation_metrics,event_field,canonical_hash,file_hash)
from rl_v4.admission import assert_development_source


def _strata(ep):
    cell=ep.metadata['opening_cell']
    out=dict(opening_cell=cell if cell.endswith('|has_baneling') else 'no_baneling')
    entry=first_entry(ep)
    if entry is None:return out
    f=entry['entry_features']
    d=float(f['entry_bane_dist']); count=int(f['visible_bane_count'])
    ready=int(f['ready_hydras_at_entry']); clump=float(f['ally_clump_at_entry'])
    out.update(entry_bane_dist='<=3.0' if d<=3 else '(3.0,4.0]' if d<=4 else '>4.0',
               visible_bane_count='1' if count==1 else '>=2' if count>=2 else '0',
               ready_hydras_at_entry=str(ready) if ready<2 else '>=2',
               ally_clump_at_entry='<=2.5' if clump<=2.5 else '>2.5',
               bane_killable_soon='yes' if f['bane_killable_soon'] else 'no')
    return out


def build_capability_card(k0,k1,seed=17,bootstrap_samples=2000):
    """Inputs are indexed EvaluationEpisodes from load_evaluations()."""
    keys=align_arms(dict(K0=k0,K1=k1))
    for key in keys:
        a,b=k0[key],k1[key]
        if a.metadata['library']!='K0' or b.metadata['library']!='K1':
            raise ValueError('capability comparison requires K0 against K1')
        if a.metadata['schedule_sha256']!=b.metadata['schedule_sha256']:
            raise ValueError('capability card requires a fixed common schedule')
        assert_common_entry(a,b)
        for ep in (a,b):
            meta=ep.metadata
            path=meta.get('manifest_source',{}).get('manifest_path',ep.path)
            assert_development_source(path,meta.get('panel',''),meta['sc2_seed'],meta['scenario_sha256'])
    # A card is tied to one learned snapshot/seed. Multi-seed confirmations
    # belong in closed_loop_eval, not a pooled skill with ambiguous identity.
    if len({key[0] for key in keys}) != 1:
        raise ValueError('generate one capability card per frozen training seed')
    categories=dict(opening_cell=['compact|has_baneling','spread|has_baneling','no_baneling'],
        entry_bane_dist=['<=3.0','(3.0,4.0]','>4.0'],visible_bane_count=['1','>=2'],
        ready_hydras_at_entry=['0','1','>=2'],ally_clump_at_entry=['<=2.5','>2.5'],
        bane_killable_soon=['yes','no'])
    labels={key:_strata(k0[key]) for key in keys}
    strata=[];unknown=[]
    for dimension,values in categories.items():
        for value in values:
            members=[key for key in keys if labels[key].get(dimension)==value]
            stat=paired_summary([k0[k].won for k in members],[k1[k].won for k in members],seed,bootstrap_samples)
            ci=stat['paired_difference_bootstrap95']
            if stat['n']<15:level='uncertain_low_n'
            elif stat['mcnemar_exact_p']<.05 and ci[0]>0:level='supported'
            elif stat['mcnemar_exact_p']<.05 and ci[1]<0:level='negative'
            else:level='uncertain'
            row=dict(dimension=dimension,condition=value,**stat,evidence_level=level,
                     inference_unit='whole_game',entry_reference='K0 first common pre-action entry')
            strata.append(row)
            if level.startswith('uncertain'):
                unknown.append(dict(dimension=dimension,condition=value,n=stat['n'],
                                    reason='n<15' if stat['n']<15 else 'paired effect unresolved',
                                    paired_difference_bootstrap95=ci))
    regressions=[]
    for key in keys:
        a,b=k0[key],k1[key]
        if a.won and not b.won:
            metrics=observation_metrics(b)
            regressions.append(dict(sc2_seed=key[1],scenario_sha256=b.metadata['scenario_sha256'],
                opening_cell=b.metadata['opening_cell'],entry_features=(first_entry(a) or {}).get('entry_features'),
                windows=[dict(entry_step=event_field(w,'entry_step'),end_step=event_field(w,'end_step'),
                        duration_beats=event_field(w,'end_step')-event_field(w,'entry_step'),
                        reason=event_field(w,'reason')) for w in b.windows],
                key_hp_events=metrics['multi_hit_events'],failure_stage_proxy=metrics['failure_stage_proxy'],
                K0_path=str(a.path),K1_path=str(b.path)))
    regressions.sort(key=lambda row:(-len(row['key_hp_events']),row['sc2_seed']))
    nongames=[key for key in keys if labels[key]['opening_cell']=='no_baneling']
    import numpy as np
    changed=[key[1] for key in nongames if not np.array_equal(k0[key].arrays['actions'],k1[key].arrays['actions'])]
    metrics={name:aggregate_metrics([arm[k] for k in keys]) for name,arm in (('K0',k0),('K1',k1))}
    ref=k0[keys[0]].metadata; new=k1[keys[0]].metadata
    card=dict(schema='grounded-capability-card-v1',target_slot='bane_response',evidence_role='development',
        training_seed=keys[0][0],source_sha256=ref['source_sha256'],expert_sha256=ref['expert_sha256'],
        schedule_sha256=ref['schedule_sha256'],K0_library_sha256=ref['library_sha256'],
        K0_model_sha256=ref['model_sha256'],K0_num_latents=ref['num_latents'],
        K0_initial_latent_z=ref['initial_latent_z'],
        K1_library_sha256=new['library_sha256'],K1_model_sha256=new['model_sha256'],
        K1_num_latents=new['num_latents'],K1_initial_latent_z=new['initial_latent_z'],
        interface=dict(executors='schedule scope: all_live or threatened_units',
                       target='currently visible enemy Banelings',entry='frozen JSON scheduler',
                       primitive_actions='native legal 11-way action mask',
                       termination='visible-threat exit, bounded duration, or episode end',
                       handover='same frozen post_handover contract for K0 and K1'),
        overall=paired_summary([k0[k].won for k in keys],[k1[k].won for k in keys],seed,bootstrap_samples),
        trigger_statistics={name:{key:row[key] for key in ('total_games','triggered_games','trigger_rate',
                   'windows','duration','entry_unit_kind_counts')} for name,row in metrics.items()},
        applicability=strata,tactical_effects=metrics,
        handover_and_failure={name:{key:row[key] for key in ('termination_counts','handover_attackable_mean',
                    'failure_stage_proxies')} for name,row in metrics.items()},
        counterexamples=regressions[:5],regression_games_total=len(regressions),unknown_regions=unknown,
        no_baneling_noninterference=dict(n=len(nongames),action_changed_seeds=changed,
                                       passed=not changed if nongames else None),
        paired_sources=[dict(sc2_seed=key[1],scenario_sha256=k0[key].metadata['scenario_sha256'],
                             K0_sha256=file_hash(k0[key].path),K1_sha256=file_hash(k1[key].path)) for key in keys],
        limitations=[
          'Strata and p values are exploratory; multiple comparisons do not automatically admit a skill.',
          'First-entry strata use common pre-action evidence; later windows are endogenous to each policy.',
          'Simultaneous HP losses are public proxies, not proof of Baneling splash causation.',
          'An unseen Baneling is not a confirmed kill; disappearance is reported as unknown.',
          'Cooldown resets are observed-shot proxies, not guaranteed damage or a causal damage attribution.',
          'Episode-end last transitions without a subsequent public frame are unobserved.',
          'Command directions describe chosen actions, not guaranteed physical displacement.'
        ])
    card['card_sha256']=canonical_hash(card)
    return card


def markdown(card):
    text=['# 爆虫威胁响应技能能力卡','',
      '开发证据；不自动入库。多人同时掉血是代理指标，失去视野不记为确证击杀。','',
      f"整局配对：{card['overall']['n']} 局；K0 {card['overall']['baseline_wins']} 胜，K1 {card['overall']['candidate_wins']} 胜；救 {card['overall']['rescued']} / 丢 {card['overall']['lost']}。",'',
      '## 接口与触发','',json.dumps(card['interface'],ensure_ascii=False),
      '', '```json',json.dumps(card['trigger_statistics'],ensure_ascii=False,indent=2),'```','',
      '## 适用条件（按共同首次进入状态分层）','',
      '| 条件 | n | K0 | K1 | 救/丢/净 | p | 证据 |',
      '| --- | ---: | ---: | ---: | --- | ---: | --- |']
    for r in card['applicability']:
        text.append(f"| {r['dimension']}={r['condition']} | {r['n']} | {r['baseline_wins']} | {r['candidate_wins']} | {r['rescued']}/{r['lost']}/{r['net']} | {r['mcnemar_exact_p']:.4g} | {r['evidence_level']} |")
    for title,key in (('战术结果与行为画像','tactical_effects'),('终止、交接与失败初筛','handover_and_failure'),
                      ('反例（最多五例）','counterexamples'),('未知区域','unknown_regions'),('证据限制','limitations')):
        text+=['',f'## {title}','','```json',json.dumps(card[key],ensure_ascii=False,indent=2),'```']
    return '\n'.join(text)+'\n'


def main(args=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--k0',action='append',required=True);p.add_argument('--k1',action='append',required=True)
    p.add_argument('--output',required=True);p.add_argument('--seed',type=int,default=17)
    p.add_argument('--bootstrap-samples',type=int,default=2000)
    cfg=p.parse_args(args)
    if cfg.bootstrap_samples<100:p.error('at least 100 bootstrap samples required')
    destination=output_path(cfg.output);destination.mkdir(parents=True,exist_ok=False)
    card=build_capability_card(load_evaluations(cfg.k0),load_evaluations(cfg.k1),cfg.seed,cfg.bootstrap_samples)
    (destination/'capability_card.json').write_text(json.dumps(card,ensure_ascii=False,indent=2)+'\n')
    (destination/'capability_card.md').write_text(markdown(card))
    print(json.dumps(dict(card_sha256=card['card_sha256'],n=card['overall']['n'],output=str(destination))))
    return card


if __name__=='__main__':main()
