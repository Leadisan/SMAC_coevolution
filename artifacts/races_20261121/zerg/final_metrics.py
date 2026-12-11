"""Publish a compact manifest of wholly audited rounds, with release decisions reported separately."""
from analyze import *
import hashlib
from conditional_checks import check
from crossing_audit import info
from summarize_lower import write
from confirmed_report import main
pairs=[('test','base','tree1','primary'),('testB','tree1','forecast','primary'),('testC','forecast','screen_snipe','primary'),('testD','screen_snipe','split_new','primary'),('testD','screen_snipe','crossplan_wing','secondary'),('testD','forecast','split_new','accepted_reference_primary'),('testD','forecast','crossplan_wing','accepted_reference_secondary')]
def compose():
 complete=[]
 for s,a,b,k in pairs:
  p=HERE/f'audit_{s}_{b}_vs_{a}.json'
  if not p.exists():continue
  d=read(p);t=d['strata']['all'];assert d['scenario_count']==300
  complete.append(dict(split=s,reference=a,candidate=b,role=k,old_wins=t['before'],wins=t['after'],games=t['n'],gain=t['gain'],loss=t['loss'],delta=t['delta'],paired_ci=t['paired_bootstrap_interval'],win_wilson=t['win_interval'],p=t['p_two_sided'],target=t['after']>=256,source=p.name,sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
 return complete
if __name__=='__main__':
 a=check('testC','forecast','screen_snipe',lambda c:c['bane']==0);b=check('testD','screen_snipe','split_new',lambda c:c['compact']);out=dict(audited=compose(),unmodified_condition_checks=[r for r in (a,b) if r],development_cross=info(),target='more than 85% among 300 fresh whole games / at least 256 wins');(HERE/'complete_rounds.json').write_text(json.dumps(out,indent=2));write();main()
