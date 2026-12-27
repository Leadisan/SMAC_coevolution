"""Read-only policy diagnosis on the first numbered team in each task.
Selected after development analysis. No new fitting and no selection by held-out score.
"""
from replicate7 import Y,Z,save,read
import numpy as np
def wood():
    d=Y/'28101';panel=Y/'held'/'28101'/'id'
    plans=read(d/'plans'/'f113.json')
    skill=next(x for x in plans['invent'] if x['name']=='stagger_harvest')
    assert skill['gate']=='role==0 and reqM and not mw and not pick and not wood and not cut and not fc and faceL and faceF and fReady and t+dt<=13'
    assert any(h['when']==skill['gate']for h in plans['priority'])
    def measure(p):
        with np.load(p) as r:f,a=r['states'].astype(int),r['actions']
        reqM,mw,pick,wood,cut,fc,faceL,faceF,fReady,dt=[f[:-1,:,i] for i in [48,46,47,17,21,49,13,14,53,8]]
        m=(reqM==1)&(mw+pick+wood+cut+fc==0)&(faceL*faceF*fReady>0)&(np.arange(18)[:,None]+dt<=13)
        both=(a[:,:,0]==5)&(a[:,:,1]==5)
        pair=(a==10).sum(2)>1
        return dict(n=len(m[0]),wins=int(f[-1,:,22].sum()),double_supply=int(pair.any(0).sum()),
            coharvest=int(both.any(0).sum()),gate_decisions=int(m.sum()),gate_episodes=int(m.any(0).sum()),
            wait_if_gate=int((a[:,:,0][m]==0).sum()),skill_success=int(((a[:,:,0]==0)&(f[1:,:,19]==1)&(f[1:,:,21]==0)&m).sum()),
            harvest_if_gate=int((a[:,:,0][m]==5).sum()),wins_if_gate=int(f[-1,m.any(0),22].sum()),
            warrior_to_miner=int((a[:,:,0]==10).any(0).sum()),forager_to_miner=int((a[:,:,1]==10).any(0).sum()))
    spec=read(panel/'index.json')['traces']
    dev={a:measure(d/(a+'_dev.npz'))for a in ['base','init1','f112','f113']}
    ids={a:measure(panel/spec[a]['file'])for a in ['f111','f112','preT3','f113','withoutD','withoutT','withoutBoth','withoutLast','withoutPriority','withoutRoute','keepPreviousT']}
    save(Y/'case28101.json',dict(skill=skill,dev=dev,id=ids))
def zealot():
    d=Z/'29101'
    def measure(episodes):
        result={}
        for name in ['stalker','zealot']:
            g=[e for e in episodes if e['vanguard']==name]
            def count(test):return sum(any(test(t) for t in e['trace']) for e in g)
            result[name]=dict(n=len(g),wins=sum(e['win']for e in g),east=sum(e['trace'][0][7+e['slot']]==4 for e in g),
                west=sum(e['trace'][0][7+e['slot']]==5 for e in g),lead_down_by_tick12=sum(any(t[14]==0 for t in e['trace'][:13]) for e in g),
                shared_target_pre_loss=count(lambda t:t[0]==5 and t[13]==1))
        return result
    dev={a:measure(read(d/(a+'.json'))['dev'])for a in ['base','init1','112','113']}
    ids={a:measure(read(Z/'held'/'29101'/'id'/(a+'.json'))['episodes'])for a in ['00','10','01','11','open','ppo','noT','noD','neither']}
    save(Z/'case29101.json',dict(dev=dev,id=ids))
if __name__=='__main__':
    import sys
    if 'craft'in sys.argv:wood()
    if 'smac'in sys.argv:zealot()
