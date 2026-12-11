"""On fixed development cohorts only, separate missing behavior from failure to select an available behavior."""
from summary import P,rows,gettrace,features
from collections import Counter
import json

def table(stage,arms,ids):
    records={a:rows(stage,a) for a in arms};assert all(set(ids)<=set(v) for v in records.values());rows_out=[];total={a:0 for a in arms};baseline=arms[0]
    for i in ids:
        values={a:r[i]['outcome']=='win' for a,r in records.items()};w=[a for a,s in values.items() if s]
        for a,q in values.items():total[a]+=q
        row=dict(i=i,seed=records[baseline][i]['seed'],winners=w,missing=not w,base_won=values[baseline]);rows_out.append(row)
    return dict(stage=stage,n=len(ids),wins=total,oracle_wins=sum(bool(r['winners']) for r in rows_out),never_solved=[r['seed'] for r in rows_out if r['missing']],rows=rows_out)

def main():
    arms=['champ','fire_trial','fire_once','glm_now','glm_later','crossfire','medical_risk','role_trial','relay','lure','lure_one','field_full']
    ids=[i for i in range(1,49) if features(gettrace('R1','champ',i)[0])['med']];d=table('R1',arms,ids)
    arms2=['champ','support_shot','crossfire','safety_fire','safety_all','glm_now'];ids2=[i for i in range(1,65) if features(gettrace('R2','champ',i)[0])['med']];e=table('R2',arms2,ids2)
    desc='Same prespecified standard development cases for all arms per panel. Oracle accesses realized terminal outcome; upper bound on choosing one of these fixed whole-game strategies, not deployable. Different option sets mean the two oracle rates should not be pooled.'
    (P/'development_library_coverage.json').write_text(json.dumps(dict(R1=d,R2=e,note=desc),indent=2));print(d['wins'],d['oracle_wins'],d['never_solved']); print(e['wins'],e['oracle_wins'],e['never_solved'])
if __name__=='__main__':main()
