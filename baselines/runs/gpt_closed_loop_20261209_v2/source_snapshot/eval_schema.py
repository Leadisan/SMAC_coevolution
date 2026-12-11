"""The shared result-bundle schema; validation is executable in scoreboard.py."""
from scoreboard import REQUIRED,validate

FAIRNESS_LEDGER={
 'information':['obs_mode','execution_observations','communication','training_critic_state'],
 'prior':['prior_source','llm_model','expert_data','initial_checkpoint'],
 'interaction':['env_steps_budget','actual_env_steps','development_steps','imagined_steps'],
 'selection':['training_seed','hyperparameter_trials','candidate_count','selection_panel'],
 'deployment':['wall_clock_sec','llm_tokens','llm_calls','latency_seconds','hardware'],
}

def validate_ledger(bundle):
 validate(bundle)
 if not isinstance(bundle.get('fairness_ledger'),dict):raise ValueError('missing fairness ledger')
 missing=set(FAIRNESS_LEDGER)-set(bundle['fairness_ledger'])
 if missing:raise ValueError('missing ledger sections: '+str(sorted(missing)))
 return bundle
