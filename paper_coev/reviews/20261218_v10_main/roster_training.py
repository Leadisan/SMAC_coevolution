"""Recover exact training roster starts by replaying the CPU sampler and matching every stored identity."""
from check_rosters import HERE,X,read,Counter,json,roster
from paper_coev.vec_env import SMACv2EpisodeFactory
from paper_coev.coev_v9.trainer_v9 import _spec_matches_cells
from paper_coev.coev_v5.protocol_v5 import _identity
from paper_coev.coev_v6.contracts import spec_matches_scope

def run():
    allrows={}
    for i in [2,1,3]:
        k=f'r{i}'
        tot=Counter()
        seeds={}
        for f in sorted(X.glob('seeds/s*/decisions/full_'+k+'_job.json')):
            job=read(f)['training']
            assert job['kind']=='train' and job['round']==i
            tr=read(X/'jobs'/job['tag']/'result.json')
            observed=tr['resets']
            seed=job['seed']
            native=seed*10000+100000+80000*i
            cells=job['lib'][k]['task']['cells']
            c=Counter()
            for j,worker in enumerate(observed):
                factory=SMACv2EpisodeFactory('protoss','in_dist',5,native+31+1307*(j+1))
                for r,expected in enumerate(worker):
                    for _ in range(128):
                        spec=factory.next_spec()
                        if j>=5 or _spec_matches_cells(spec,cells):break
                    if r==0:spec=SMACv2EpisodeFactory('protoss','in_dist',5,native+20000+j).next_spec()
                    assert _identity(spec)==expected
                    team=roster(spec['ally_team'])
                    c['resets']+=1
                    if team in ('2s3z','3s2z'):
                        c[team]+=1
                        c[team+'_in_configured_scope']+=int(_spec_matches_cells(spec,cells))
                        c[team+'_reflect']+=int(spec['meta']['spawn_kind']=='reflect')
            assert c['resets']==tr['stats']['episodes']+8
            tot.update(c)
            seeds[seed]=dict(cells=cells,starts=c,active=tr['stats']['active'])
        print(k,tot)
        allrows[k]=dict(seeds=seeds,starts=tot)
    (HERE/'roster_training.json').write_text(json.dumps(allrows,indent=2)+'\n')
if __name__=='__main__':run()
