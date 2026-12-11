"""Offline upper-layer prompts, strict proposals and evidence audits; no API calls.

The LLM is frozen. Evolution here updates system context and executable schedules,
not LLM parameters. A caller must keep the pre-training K0 gap summary identical
across arms; this helper cannot audit undisclosed external conversations.
"""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import re
import sys

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from rl_v4.paths import output_path
from rl_v4.option_analysis import canonical_hash,require_hash

MECHANISM='system_context_and_schedule_update_frozen_llm'
CARD_PROVENANCE_FIELDS=('card_sha256','evidence_role','target_slot','training_seed','source_sha256',
    'expert_sha256','schedule_sha256','K0_library_sha256','K0_model_sha256','K0_num_latents','K0_initial_latent_z',
    'K1_library_sha256','K1_model_sha256','K1_num_latents','K1_initial_latent_z')
TEMPLATE='''You update a frozen executable bane_response scheduler from public evidence.
Return exactly proposal_budget candidates as JSON only, with this schema:
{"proposals":[{"schedule":<valid schedule JSON>,"rationale":{"text":"a falsifiable reason",
"evidence":[{"path":"/JSON/pointer/in/capability_card","value":<exact supplied value>}]}}]}.
Use only declared public scheduler fields, no code, hidden state, or chosen unit actions.
Both K0 and K1 must execute each candidate unchanged. Keep failure counterexamples
and unknown regions in mind. Evidence references must exist and match exactly.
Do not claim LLM weight learning or a guaranteed performance improvement.
No extra candidates, unlisted keys, or executable code.
'''

OLD_DESCRIPTION=dict(schema='grounded-capability-card-v1',evidence_role='legacy_description',
    target_slot='bane_response',
    interface=dict(executors='Hydralisks and Zerglings within the legacy per-unit threat radius',
                   target='visible enemy Banelings',termination='bounded scheduler option window',
                   handover='return to common Zerg baseline and configured post_handover'),
    description='K0 preserves original anti-Baneling evasion/spread: a ready Hydra may shoot a killable visible Baneling; otherwise the rule seeks a legal improving escape direction. A rule may find no improving move.',
    trigger_statistics=None,applicability=[],tactical_effects={},handover_and_failure={},counterexamples=[],
    evidence_limits='No S_bane learned capability, K1 outcomes, counterexamples or inferred applicability are supplied.',
    unknown_regions=['Learned K1 effectiveness and failure boundaries are unknown in this treatment.'])


def build_upper_prompt(mode,gap_summary,capability_card,p0_schedule,proposal_budget=3):
    from rl_v4.zerg_option_shell import validate_schedule
    if mode not in ('stale','grounded'):raise ValueError('mode must be stale or grounded')
    if type(proposal_budget) is not int or not 1<=proposal_budget<=16:
        raise ValueError('proposal_budget must be an integer in [1,16]')
    if not isinstance(gap_summary,(str,dict)) or not gap_summary:
        raise ValueError('nonempty frozen K0 gap summary required')
    schedule=validate_schedule(p0_schedule)
    if mode=='grounded':
        if not isinstance(capability_card,dict) or capability_card.get('evidence_role')!='development':
            raise ValueError('grounded prompt requires a development capability card')
        required=('interface','applicability','tactical_effects','handover_and_failure','counterexamples','unknown_regions')
        if any(k not in capability_card for k in required):raise ValueError('incomplete capability evidence')
        card=deepcopy(capability_card)
        if 'card_sha256' in card and card['card_sha256']!=canonical_hash({k:v for k,v in card.items() if k!='card_sha256'}):
            raise ValueError('capability card hash mismatch')
        if any(name not in card for name in CARD_PROVENANCE_FIELDS):
            raise ValueError('capability card missing frozen library/model/latent provenance')
        for name in CARD_PROVENANCE_FIELDS:
            if name.endswith('_sha256'):require_hash(card[name],name)
        if card['schedule_sha256']!=canonical_hash(schedule):
            raise ValueError('capability card P0 differs from supplied P0 schedule')
        if type(card['training_seed']) is not int or card['training_seed']<0:
            raise ValueError('invalid capability card training seed')
        for library in ('K0','K1'):
            k,z=card[library+'_num_latents'],card[library+'_initial_latent_z']
            if (type(k) is not int or k<0 or type(z) is not int
                    or (k==0 and z!=-1) or (k>0 and not 0<=z<k)):
                raise ValueError('invalid capability card fixed latent identity')
    else:
        # Intentionally never serialize/hash/read the K1 argument in stale mode.
        card=deepcopy(OLD_DESCRIPTION)
    context=dict(proposal_budget=proposal_budget,gap_summary=deepcopy(gap_summary),
                 p0_schedule=schedule,capability_card=card,
                 scheduler_schema=scheduler_schema())
    prompt=TEMPLATE+'\nINPUT_JSON\n'+json.dumps(context,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False)
    import hashlib
    return dict(prompt=prompt,context=context,mode=mode,proposal_budget=proposal_budget,
        prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
        input_card_sha256=canonical_hash(card),gap_summary_sha256=canonical_hash(gap_summary),
        p0_schedule_sha256=canonical_hash(schedule),prompt_template_sha256=canonical_hash(TEMPLATE),
        coevolution_mechanism=MECHANISM)


def scheduler_schema():
    """Declarative field inventory; the runtime validator remains authoritative."""
    return dict(version=1,target_slot='bane_response',
      root_fields=['version','name','description','target_slot','mode','entry','scope','termination','post_handover'],
      mode=['legacy_parity','conditional'],scope=['all_live','threatened_units'],
      entry_fields=['require_visible_enemy_bane','min_bane_dist_le','compact_dist_le','spread_dist_le',
                    'min_visible_banes','min_ally_clump_le','max_ready_hydras_le','enemy_bane_min_hp_gt',
                    'allowed_cells','reenter_cooldown_beats'],
      termination_fields=['exit_if_no_visible_bane','exit_bane_dist_gt','max_window_beats','allow_policy_handover'],
      post_handover_fields=['duration_beats','prioritize_damaged_bane','suppress_ling_kite',
                            'apply_fm_during_option','apply_fm_post_handover'])


def _pointer(obj,path):
    if not isinstance(path,str) or not path.startswith('/') or len(path)>1024:
        raise ValueError('evidence path must be a bounded JSON pointer')
    value=obj
    for raw in path.split('/')[1:]:
        part=raw.replace('~1','/').replace('~0','~')
        if isinstance(value,dict) and part in value:value=value[part]
        elif isinstance(value,list) and part.isdecimal() and int(part)<len(value):value=value[int(part)]
        else:raise ValueError('evidence path does not exist: '+path)
    return value


def parse_upper_response(response,bundle,llm_config=None):
    """Compile exactly N JSON schedules; verify every cited field/value.

    Returns an audit containing the schedules and source hashes. This validates
    the existence and quoted value of evidence, not the truth of free-text causal
    arguments; those still require paired execution.
    """
    from rl_v4.zerg_option_shell import validate_schedule
    if isinstance(response,str):
        if len(response.encode())>262144:raise ValueError('response too large')
        text=response.strip()
        match=re.fullmatch(r'```(?:json)?\s*\n(.*)\n```',text,re.S)
        if match:text=match.group(1)
        def no_duplicates(pairs):
            d={}
            for key,value in pairs:
                if key in d:raise ValueError('duplicate JSON key')
                d[key]=value
            return d
        response=json.loads(text,object_pairs_hook=no_duplicates,
                            parse_constant=lambda x:(_ for _ in ()).throw(ValueError('nonfinite JSON')))
    if not isinstance(response,dict) or set(response)!={'proposals'} or not isinstance(response['proposals'],list):
        raise ValueError('expected only a proposals list')
    if len(response['proposals'])!=bundle['proposal_budget']:
        raise ValueError('proposal count differs from frozen budget')
    # Rebuild to detect edits to a prompt bundle between proposal and audit.
    context=bundle['context']
    rebuilt=build_upper_prompt(bundle['mode'],context['gap_summary'],context['capability_card'],
                               context['p0_schedule'],bundle['proposal_budget'])
    import hashlib
    if (not isinstance(bundle.get('prompt'),str)
            or hashlib.sha256(bundle['prompt'].encode()).hexdigest()!=bundle['prompt_sha256']
            or bundle['prompt']!=rebuilt['prompt']
            or canonical_hash(context)!=canonical_hash(rebuilt['context'])):
        raise ValueError('modified actual prompt/context')
    for key in ('prompt_sha256','input_card_sha256','gap_summary_sha256','p0_schedule_sha256',
                'prompt_template_sha256','coevolution_mechanism'):
        if bundle[key]!=rebuilt[key]:raise ValueError('modified prompt bundle')
    proposals=[];hashes=[]
    for proposal in response['proposals']:
        if not isinstance(proposal,dict) or set(proposal)!={'schedule','rationale'}:
            raise ValueError('proposal must contain schedule and rationale only')
        schedule=validate_schedule(proposal['schedule'])
        why=proposal['rationale']
        if not isinstance(why,dict) or set(why)!={'text','evidence'}:
            raise ValueError('rationale requires text and exact evidence references')
        if not isinstance(why['text'],str) or not 1<=len(why['text'])<=8000:
            raise ValueError('invalid rationale text')
        if not isinstance(why['evidence'],list) or not 1<=len(why['evidence'])<=32:
            raise ValueError('at least one bounded evidence reference is required')
        for evidence in why['evidence']:
            if not isinstance(evidence,dict) or set(evidence)!={'path','value'}:
                raise ValueError('invalid evidence reference')
            actual=_pointer(context['capability_card'],evidence['path'])
            if canonical_hash(actual)!=canonical_hash(evidence['value']):
                raise ValueError('evidence value differs from capability card')
        sha=canonical_hash(schedule)
        if sha in hashes:raise ValueError('duplicate compiled schedule candidate')
        hashes.append(sha);proposals.append(dict(schedule=schedule,rationale=deepcopy(why),compiled_schedule_sha256=sha))
    if llm_config is not None and not isinstance(llm_config,dict):raise ValueError('LLM config must be a dictionary')
    return dict(schema='upper-proposal-audit-v1',mode=bundle['mode'],proposal_budget=bundle['proposal_budget'],
        prompt_sha256=bundle['prompt_sha256'],input_card_sha256=bundle['input_card_sha256'],
        gap_summary_sha256=bundle['gap_summary_sha256'],p0_schedule_sha256=bundle['p0_schedule_sha256'],
        prompt_template_sha256=bundle['prompt_template_sha256'],compiled_schedule_sha256=hashes,
        card_provenance=({key:deepcopy(context['capability_card'][key]) for key in CARD_PROVENANCE_FIELDS}
                         if bundle['mode']=='grounded' else None),
        proposals=proposals,llm_config=deepcopy(llm_config or {}),coevolution_mechanism=MECHANISM,
        evidence_audit='all cited JSON pointers and exact values checked; free-text causality needs execution')


def main(args=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=('stale','grounded'),required=True)
    p.add_argument('--gap',required=True);p.add_argument('--card');p.add_argument('--p0',required=True)
    p.add_argument('--proposal-budget',type=int,default=3);p.add_argument('--response');p.add_argument('--llm-config')
    p.add_argument('--output',required=True)
    cfg=p.parse_args(args)
    bundle=build_upper_prompt(cfg.mode,json.loads(Path(cfg.gap).read_text()),
        json.loads(Path(cfg.card).read_text()) if cfg.card else None,json.loads(Path(cfg.p0).read_text()),cfg.proposal_budget)
    folder=output_path(cfg.output);folder.mkdir(parents=True,exist_ok=False)
    (folder/'prompt.txt').write_text(bundle['prompt'])
    (folder/'prompt_bundle.json').write_text(json.dumps(bundle,ensure_ascii=False,indent=2)+'\n')
    if cfg.response:
        audit=parse_upper_response(Path(cfg.response).read_text(),bundle,
                    json.loads(Path(cfg.llm_config).read_text()) if cfg.llm_config else None)
        (folder/'proposal_audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n')
        for i,proposal in enumerate(audit['proposals']):
            (folder/f'p1_{i:02d}.json').write_text(json.dumps(proposal['schedule'],ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(prompt_sha256=bundle['prompt_sha256'],output=str(folder),api_calls=0)))
    return bundle


if __name__=='__main__':main()
