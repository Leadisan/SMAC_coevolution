from quorum_compare import *
from rank_team import *
if __name__=='__main__':
 for s in sys.argv[1].split(','):
    cm,rr=run_split(s);q=Counter();rows={r['i']:r for r in rr};m=native.read(native.manifest(s))
    for i,ep in enumerate(m['episodes'],1):
        pars=ep['episode_config'];team=pars['team_gen']['ally_team'];pos=pars['ally_start_positions']['item'];hi='colossus' not in team and team.count('stalker')>=4 and max(math.dist(p,t) for p in pos for t in pos)>6
        hist=s.startswith('arch_');b=archived(s[5:],i,'original') if hist else fetch(s,BASE,i)
        if not b:continue
        if hi:
            x=fetch(s,'ready_relay',i)
            if not x:continue
            result=x['outcome']
        elif i in rows:result=rows[i]['new']
        elif 'stalker' not in team:
            x=archived(s[5:],i,'expanded') if hist else fetch(s,NONGIANT,i)
            if not x:continue
            result=x['outcome']
        else:continue
        base=b['outcome']=='win';win=result=='win';q.update(n=1,old=int(base),new=int(win),gain=int(win>base),loss=int(win<base))
    print(s,dict(q))
