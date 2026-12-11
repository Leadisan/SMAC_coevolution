from data import *
if __name__=='__main__':
 setting=read(D/'third_candidate_qualification.json');eligible=[];raw={};complete=True
 for arm in setting['selection']:
    groups=[]
    for s in ['qualify3','qualify4']:
        z=st(s,'forecast',arm,0,48);groups.append(z);complete&=z['n']==48
    raw[arm]=groups
    if len(groups)==2 and all(g['n']==48 and g['win']>g['old'] and g['gain']>0 for g in groups) and sum(g['gain'] for g in groups)>=4:eligible.append(arm)
 res=dict(complete=bool(complete),required=setting['gate'],candidate_results=raw,passes=eligible)
 if complete:(D/'third_candidate_gate_audit.json').write_text(json.dumps(res,indent=2))
 print(res)
