"""Compare completed native simulations at fixed horizon, including frozen opening-sign deployment."""
import gzip,json,math
from collections import Counter
from pathlib import Path
HERE=Path(__file__).resolve().parent
def first_trace(path):
    with gzip.open(path/'trace.jsonl.gz','rt') as f:return json.loads(next(f))
def result(path):return json.loads((path/'result.json').read_text())['episode']
def aggregate(rows):
    def paired(a,b):
        ref=sum(r[a]=='win' for r in rows);alt=sum(r[b]=='win' for r in rows)
        return {'n':len(rows),'reference':ref,'candidate':alt,'saved':sum(r[a]!='win' and r[b]=='win' for r in rows),'lost':sum(r[a]=='win' and r[b]!='win' for r in rows)}
    return {f'{b}_vs_{a}':paired(a,b) for a,b in [('impact_delay','glm_contact4'),('impact_delay','learned_contact4'),('impact_delay','contact_by_spawn'),('learned_contact4','contact_sign_by_spawn'),('contact_off7','glm_contact7')]}
def main():
    rows=[]
    for s in ['train1','train2','train3']:
        for i in range(1,25):
            path=HERE/'development/games'/s
            results={}
            for a in ['impact_delay','glm_contact4','learned_contact4','contact_off7','glm_contact7']:
                at=path/a/f'{i:03}'/'1'
                if not (at/'result.json').is_file():break
                results[a]=result(at)
            if len(results)!=5:continue
            assert len({v['initial_state_sha256'] for v in results.values()})==1
            own=first_trace(at)['allies']
            threshold=sum(u[0]==74 for u in own.values())>=4 and max(math.dist(u[1],v[1]) for u in own.values() for v in own.values())>9
            row={'split':s,'index':i,'region':threshold}
            row.update({k:r['outcome'] for k,r in results.items()})
            row['contact_by_spawn']=row['glm_contact4' if threshold else 'impact_delay']
            row['contact_sign_by_spawn']=row['glm_contact4' if threshold else 'learned_contact4']
            rows.append(row)
    result_summary={name:aggregate(rr) for name,rr in [('all',rows),('scattered4',[r for r in rows if r['region']]),('other',[r for r in rows if not r['region']])]}
    (HERE/'development/contact_pair_results.json').write_text(json.dumps({'comparisons':result_summary,'native_paired_openings':rows},indent=2))
    print(result_summary['all'],len([r for r in rows if r['region']]))
if __name__=='__main__':main()
