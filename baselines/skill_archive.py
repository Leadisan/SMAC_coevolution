"""Extract bounded neural options and empirical contracts from real rollouts.

This is a versioned RL skill archive, not a QD algorithm or a code-skill miner.
No candidate is promoted automatically to an existing human knowledge base.
"""
import json
from pathlib import Path
import numpy as np
from common import save,digest,file_hash
from scoreboard import wilson

def executable_plan(plan):
 return {'skills':[{k:s[k] for k in ('skill_id','training_weight','entropy_coef','damage_weight','survival_weight')} for s in sorted(plan['skills'],key=lambda s:s['skill_id'])], 'routing':plan['routing']}

def extract_options(evaluations,plan,checkpoint,output):
 rows=[]
 for z,ev in enumerate(evaluations):
  segments=[s for ep in ev['episodes'] for s in ep['options']]
  hashes=[{'case_id':ep['case_id'],'trajectory_hash':digest(ep['options'])} for ep in ev['episodes']]
  health_delta=[s['end']['mean_health']-s['start']['mean_health'] for s in segments]
  by_context={}
  for context in ['low_health','enemy_visible','no_visible_enemy']:
   matches=[s for s in segments if ('low_health' if s['start']['mean_health']<.3 else 'enemy_visible' if s['start']['visible_enemies'] else 'no_visible_enemy')==context]
   by_context[context]={'segments':len(matches),'mean_health_change':float(np.mean([s['end']['mean_health']-s['start']['mean_health'] for s in matches])) if matches else None}
  rows.append({'skill_id':z,'executor':{'checkpoint':str(checkpoint),'checkpoint_sha256':file_hash(checkpoint),'latent_id':z},
   'contract':{'actors':'all living allied agents, shared skill ID','targets':'selected by neural local-observation policy within each agent legal target mask','initiation':'any nonterminal state; measured support below is narrower','primitive_actions':'only per-agent legal SMACv2 actions','termination':{'horizon':plan['routing']['option_horizon'],'early':'environment terminal'},'success_check':'report full-game wins separately from segment health/reward changes'},
   'observed_support':by_context,'segments':len(segments),'mean_health_change':float(np.mean(health_delta)) if health_delta else None,
   'full_game_evidence':{'wins':ev['wins'],'games':ev['games'],'wilson95':wilson(ev['wins'],ev['games'])},
   'trajectory_provenance':hashes,'status':'evaluated_candidate','generalization_validated':False,'hypothesis':next(s['description'] for s in plan['skills'] if s['skill_id']==z)})
 archive={'schema':'empirical-neural-option-archive-v1','extraction':'trajectory segmentation at actual option boundaries plus latent executor binding','skills':rows,'qd_optimization':False,'automatic_expert_rule_overwrite':False}
 save(output,archive);return archive
