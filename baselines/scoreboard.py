"""Per-training-seed binomial intervals and paired tests; no pseudo-replication."""
import argparse,json,math
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy.stats import binomtest
from common import save
REQUIRED=['algorithm','commit_sha','env_balance','suite_name','training_seed','env_steps_budget','obs_mode','prior_source','wall_clock_sec','llm_tokens','protocol_hash','episodes']

def validate(bundle):
 missing=set(REQUIRED)-set(bundle)
 if missing: raise ValueError('missing metadata: '+str(sorted(missing)))
 seen=set()
 for r in bundle['episodes']:
  if type(r['outcome']) is not bool: raise ValueError('outcome must be bool')
  if type(r['steps']) is not int or r['steps']<1: raise ValueError('invalid steps')
  key=r['case_id']
  if key in seen: raise ValueError('duplicate test case within training seed')
  seen.add(key)
  if not r.get('initial_state_hash'): raise ValueError('missing actual initial state hash')
 return bundle

def wilson(w,n,z=1.959963984540054):
 if n<=0: raise ValueError('no completed games')
 p=w/n; d=1+z*z/n; c=(p+z*z/(2*n))/d; h=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d
 return [max(0.,c-h),min(1.,c+h)]

def paired(a,b):
 for k in ('env_balance','suite_name','training_seed','protocol_hash','obs_mode'):
  if a[k]!=b[k]: raise ValueError('incompatible paired metadata: '+k)
 x={r['case_id']:r for r in a['episodes']};y={r['case_id']:r for r in b['episodes']}
 if set(x)!=set(y): raise ValueError('incomplete paired panel')
 gain=loss=0
 for k in x:
  if x[k]['initial_state_hash']!=y[k]['initial_state_hash']: raise ValueError('initial state mismatch')
  gain+=not x[k]['outcome'] and y[k]['outcome'];loss+=x[k]['outcome'] and not y[k]['outcome']
 return {'games':len(x),'gained':gain,'lost':loss,'net':gain-loss,'delta':(gain-loss)/len(x),'mcnemar_exact_p':float(binomtest(gain,gain+loss,.5).pvalue) if gain+loss else 1.,'prior_sources':[a['prior_source'],b['prior_source']],'training_budgets':[a['env_steps_budget'],b['env_steps_budget']]}

def summarize(bundles):
 groups=defaultdict(list)
 for b in bundles:
  validate(b); groups[(b['algorithm'],b['env_balance'],b['suite_name'],b['protocol_hash'],b['obs_mode'],b['prior_source'],b['env_steps_budget'])].append(b)
 result=[]
 for key,items in groups.items():
  if len({x['training_seed'] for x in items})!=len(items): raise ValueError('duplicate training seed')
  rows=[]
  for b in items:
   n=len(b['episodes']);w=sum(r['outcome'] for r in b['episodes'])
   rows.append({'seed':b['training_seed'],'games':n,'wins':w,'win_rate':w/n,'wilson95':wilson(w,n)})
  rates=[r['win_rate'] for r in rows]
  result.append({'algorithm':key[0],'env_balance':key[1],'suite':key[2],'protocol_hash':key[3],'obs_mode':key[4],'prior_source':key[5],'mean_win_rate':float(np.mean(rates)),'std_across_training_seeds':float(np.std(rates,ddof=1)) if len(rates)>1 else None,'training_seeds':rows,'pooled_binomial_ci':None,'note':'No pooled Wilson or McNemar across reused test cases; seed-level variation is primary.','costs':[{'seed':b['training_seed'],**{k:b[k] for k in ['env_steps_budget','wall_clock_sec','llm_tokens']}} for b in items]})
 return result

def ood_drops(bundles):
 groups=defaultdict(dict)
 for b in bundles:
  validate(b)
  if b['suite_name'] not in ('in_dist_test','ood_roster','ood_spawn'):continue
  key=tuple(b[k] for k in ('algorithm','env_balance','training_seed','protocol_hash','obs_mode','prior_source','env_steps_budget'))
  if b['suite_name'] in groups[key]:raise ValueError('duplicate generalization result')
  groups[key][b['suite_name']]=b
 rows=[]
 for key,suites in groups.items():
  if 'in_dist_test' not in suites:continue
  base=suites['in_dist_test'];br=sum(e['outcome'] for e in base['episodes'])/len(base['episodes'])
  for name,b in suites.items():
   if name=='in_dist_test':continue
   if not base.get('checkpoint_hash') or b.get('checkpoint_hash')!=base['checkpoint_hash']:raise ValueError('zero-shot OOD requires the same frozen checkpoint hash')
   rate=sum(e['outcome'] for e in b['episodes'])/len(b['episodes'])
   rows.append({'algorithm':key[0],'env_balance':key[1],'training_seed':key[2],'suite':name,'in_dist_win_rate':br,'ood_win_rate':rate,'delta_ood_drop':br-rate,'checkpoint_hash':b['checkpoint_hash']})
 return rows
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('bundles',nargs='+',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args();rows=summarize([json.loads(p.read_text()) for p in a.bundles]);save(a.output,rows)
 print('| Algorithm | Suite | Mean win rate | Seed std | Seeds |\n| --- | --- | ---: | ---: | ---: |')
 for r in rows: print(f"| {r['algorithm']} | {r['suite']} | {r['mean_win_rate']:.3f} | {r['std_across_training_seeds']} | {len(r['training_seeds'])} |")
