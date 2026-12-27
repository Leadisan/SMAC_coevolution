from upper4 import *
from choices import *
RANK="""You are an independent selector, without access to any training results for these proposals. You have two otherwise identical teams with different learned miner policies, and 5 anonymous proposals for training the WARRIOR and FORAGER (role!=2) for 3 PPO batches while holding the miner fixed. Candidate IDs identical across teams. [] is base PPO only. All are available, any may tie or be near duplicates. The gate, features and reward are all that matter. Independently rank ALL five letters best to worst per team for actual expected native completion AFTER training, not immediate deployment. First character is the choice. In each ranking use exactly the five characters ABCDE in chosen order with no spaces. Explain the key evidence in measured temporal trajectories that determines whether and how learning priority should switch. Predict signed first versus base gain in percentage points before training. Do not assume a switch is required."""
ORDER=obj(ranking=text,prediction=text)
RANK_FORMAT=obj(A=ORDER,B=ORDER)
def ranking_data(s):
    options={}
    sc={}
    for tag,arm in candidates(s).items():
        lib=extend([],decision(s,arm,1,[]))
        options[tag]=[{k:v[k] for k in ('gate','features','reward')}for v in lib]
        sc[tag]=[score(i,lib) for i in order(s)]
    return dict(teams=initial_data(s),options=options),sc
def rank(s):
    data,sc=ranking_data(s)
    def verify(a):
        for n in 'AB':
            if sorted(a[n]['ranking'])!=list('ABCDE'):raise ValueError('permutation of ABCDE required')
    a=submit(root(s)/'calls'/'rank',RANK,data,RANK_FORMAT,verify)
    for j0,(n,i) in enumerate(zip('AB',order(s))):
        mapping={k:(arm if i==s else dict(dG='dX',dX='dG',dS='dY',dY='dS',dP='dP')[arm]) for k,arm in candidates(s).items()}
        stat=sorted(sc,key=lambda h:-sc[h][j0])
        save_json(root(i)/'plans/rank.json',dict(team=n,mapping=mapping,gpt=[mapping[h]for h in a[n]['ranking']],stat=[mapping[h]for h in stat],
                 predicted=a[n],scores={h:sc[h][j0]for h in sc}))
LATER="""Now ALL three players can learn targeted skills in addition to common PPO, including the miner. First-round package targeted only players 0 and 1, restriction lifted permanently. Propose the next round using the most recent evidence available. Consider tradeoffs, role changes, what newly reachable states suggest learning, and whether retained skills need changing. If no additional benefit is plausible, say so. No arbitrary number of skills, no forced differentiation. Output a single compact round."""
PRE="""Now ALL three players can learn targeted skills in addition to common PPO, including the miner. First-round package targeted only players 0 and 1, restriction lifted permanently. Precommit both remaining rounds (2 and 3) from this initial information. No outcomes after round 1 are known. Anticipate the likely changes in coordination and priorities without claiming to have measured them. Return two compact plans, second then third. Third can revise skills from either preceding round. No quota or required differentiation."""
def ask(s,stage):
    d=root(s)
    if stage=='pre':
        data=build(s,'open',2)
        def verify(a):
            bank=data['library']
            for k in ('second','third'):
                bank=extend(bank,a[k])
                validate(bank)
        a=submit(d/'calls'/stage,PRE,data,obj(second=schema,third=schema),verify)
        for k,v in enumerate(['second','third'],2):save_json(d/f'plans/open{k}.json',a[v])
    else:
        data=build(s,stage[:-1],int(stage[-1]))
        def verify(a):validate(extend(data['library'],a))
        a=submit(d/'calls'/stage,LATER,data,schema,verify)
        save_json(d/'plans'/(stage+'.json'),a)
