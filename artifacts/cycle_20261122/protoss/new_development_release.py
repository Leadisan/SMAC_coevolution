from formal import *
def exact_subset(arm,ids):
    v=compare('check2',arm,'protected_quorum',True);rr=[c for c in v['cases'] if c['i'] in ids];assert len(rr)==len(ids);return dict(initial_scene_indices=[min(ids),max(ids)],**aggregate(rr),changed_actions=sum('step' in r for r in rr),rows=rr)
if __name__=='__main__':
 first=list(range(1,49));last=list(range(49,97));spec={'graduate':first,'bounded_team':first,'cost_team':last}
 while not all((native.home('check2',a,i)/'completion.json').exists() and (native.home('check2','protected_quorum',i)/'completion.json').exists() for a,ids in spec.items() for i in ids):time.sleep(10)
 out={a:exact_subset(a,ids) for a,ids in spec.items()};native.write(HERE/'reports'/'new_development_full_games.json',dict(scope='Natural games. The first two prototypes share the first 48 consecutive new development starts. The cost guard was then diagnosed in scene 29; only starts 49 through 96 count toward its subsequent development validation. All formal openings independent of both halves.',models=out));print({a:{k:v[k] for k in ('n','new','old','gains','losses','changed_actions')} for a,v in out.items()})
