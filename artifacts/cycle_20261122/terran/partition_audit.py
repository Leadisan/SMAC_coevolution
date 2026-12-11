"""Verify distinct three-race registry range reservations and local model training/confirmation seeds."""
from summary import P
import json,hashlib,itertools

def seeds(k):return [e['sc2_seed'] for e in json.loads((P/'panels'/(k+'.json')).read_text())['episodes']]

def main():
 dev={k:seeds(k) for k in ['R1','R2','R3','R4','R5','Special']};formal={k:seeds(k) for k in ['A1','A2','A3','B1','B2','B3']};combined={**dev,**formal};out={}
 for a,b in itertools.combinations(combined,2):assert not set(combined[a])&set(combined[b]),(a,b)
 for k,values in combined.items():assert len(set(values))==len(values);out[k]={'n':len(values),'min':min(values),'max':max(values),'manifest_sha':hashlib.sha256((P/'panels'/f'{k}.json').read_bytes()).hexdigest()}
 ids=set().union(*map(set,dev.values()));test=set().union(*map(set,formal.values()));model=json.loads((P/'outcome_model.json').read_text());fit=set(model['scene_ids']);assert fit<=ids and not fit&test
 risk=json.loads((P/'risk_gate_fit.json').read_text());gain_seeds={e['seed'] for v in risk['data'].values() for e in v};assert gain_seeds<=set(dev['R1'])|set(dev['R2'])
 assert not set(model['train_seeds'])&ids and not set(model['train_seeds'])&test
 info={'panels':out,'distinct_development':len(ids),'distinct_formal':len(test),'value_training_scenes':len(fit),'intervention_fit_scenes':len(gain_seeds),'training_rng':model['train_seeds'],'formal_intersection':len(test&ids),'superseded_D_V_X':'Unused smoke ignored. No formal or R5 outcome used to train the continuous-value model.'}
 if (P/'enroll_startfit.json').exists():
  cf=json.loads((P/'enroll_startfit.json').read_text());train_ids={x['seed'] for x in cf['training_cases']};valid=set(dev['R5'][32:]);assert train_ids<=(set(dev['R1'])|set(dev['R3'])|set(dev['R4'])) and not train_ids&valid and not train_ids&test;info['new_start_fit']=dict(n_train=len(train_ids),n_validation=len(valid),intersections=0)
 (P/'data_partition_audit.json').write_text(json.dumps(info,indent=2));return info
if __name__=='__main__':print(main()['formal_intersection'])
