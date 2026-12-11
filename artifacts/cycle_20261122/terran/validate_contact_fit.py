from fit_contact_start import data,allows
from summary import P,rows,gettrace
from math import comb
import json

def main():
 c=json.loads((P/'enroll_startfit.json').read_text());models=c['models'];source=data('R5',33,128);assert len(source)==96
 result={}
 for name,ms in [*((k,[v]) for k,v in models.items()),('ensemble',list(models.values()))]:
  counts={'n':len(source),'base':0,'wins':0,'gain':0,'lost':0,'activated':0,'direct_native_audits':0}; entries=[];actual=rows('R5','enroll_startfit');
  for r in source:
   use=r['features'] and sum(allows(v[str(r['med'])],*r['features']) for v in ms)>len(ms)/2; use=bool(use);win=r['new'] if use else r['old'];counts['base']+=r['old'];counts['wins']+=win;counts['gain']+=win and not r['old'];counts['lost']+=r['old'] and not win;counts['activated']+=use
   if name=='ensemble' and r['i'] in actual:
    a=gettrace('R5','enroll_startfit',r['i']);b=gettrace('R5',r['arm'] if use else r['control'],r['i']);assert len(a)==len(b) and all(x['actions']==y['actions'] and x['allies']==y['allies'] and x['enemies']==y['enemies'] and x['masks']==y['masks'] for x,y in zip(a,b));counts['direct_native_audits']+=1
   entries.append(dict(i=r['i'],seed=r['seed'],medical=r['med'],features=r['features'],picked=(r['arm'] if use else r['control']),base=r['old'],win=win))
  g=counts['gain'];l=counts['lost']; counts['paired_exact_p']=min(1,2*sum(comb(g+l,j) for j in range(min(g,l)+1))/2**(g+l));result[name]={'summary':counts,'cases':entries}
 (P/'R5_contact_fit_confirmation.json').write_text(json.dumps(result,indent=2));print({k:v['summary'] for k,v in result.items()})
if __name__=='__main__':main()
