"""Cross-check receipts, masks, digests and the linked evidence before closing the native game pool."""
from pathlib import Path
import json,re,sqlite3,hashlib
from summary import P
from partition_audit import main as partitions
from confirm import verify_source

def main():
 q=sqlite3.connect(P/'queue.sqlite');st=q.execute('select stage,status,count(*) from jobs group by stage,status').fetchall();assert all(status not in ('pending','running') and not status.startswith('error') for _,status,_ in st)
 expected=['A_confirmation.json','B_confirmation.json','B_revision_vs_first.json','R1_endgames.json','R1_shot_timing_matrix.json','R1_repeated_vs_single.json','R2_training_seeds.json','R3_comparisons.json','R3_risk_validation.json','R4_late_validation.json','R5_candidates_vs_B.json','R5_contact_fit_confirmation.json','R5_ground_returns.json','R5_first_contact_mechanism.json','R5_contest_heal_mechanism.json','data_partition_audit.json','人族新一轮训练与复测.md','技能合同.md']
 assert all((P/f).exists() for f in expected)
 for n in ['champ','enroll_roster1','join_line','enroll_risk1','enroll_startfit']:verify_source(P/'locks'/f'{n}.json')
 for f in ['人族新一轮训练与复测.md','技能合同.md']:
  for dest in re.findall(r'\]\(([^)]+)\)',(P/f).read_text()):assert (P/dest).is_file(),(f,dest)
 for name in ('A_confirmation.json','B_confirmation.json','B_revision_vs_first.json'):
  s=json.loads((P/name).read_text()); assert len(s['formal_seeds'])==300 and s['pooled']['n']==300 and s['pooled']['engine_command_errors']==0
 for stage,status,n in st:
  if status=='done':assert n==len(list((P/'games'/stage).glob('*/*/result.json'))),(stage,n)
 v=json.loads((P/'R5_contact_fit_confirmation.json').read_text());assert v['ensemble']['summary']['direct_native_audits']==96
 result=dict(queue=[dict(stage=g,status=s,n=n) for g,s,n in st],native_receipts=sum(x[2] for x in st if x[1]=='done'),time_metrics='Game steps at step_mul 8, terminal aggregate primary, local effects secondary.',verified_artifacts={f:hashlib.sha256((P/f).read_bytes()).hexdigest() for f in expected},development_partition=partitions()['new_start_fit']);(P/'cycle_final_audit.json').write_text(json.dumps(result,indent=2));print(result['native_receipts'])
if __name__=='__main__':main()
