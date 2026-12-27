"""Freeze independent local tests before training any new slot."""
import sys
from .stage1 import DIR, Exclusions, build_fresh_panel, read, save_json, require, BASE_NEURAL_SKILLS_V9, sha, ROOT
from .paired import UNIT, panel_for

def freeze():
    dst=DIR/'unit_lock.json'
    if not dst.exists():
        ex=Exclusions.historical()
        panels={}
        for i,name in enumerate(UNIT):
            panel=build_fresh_panel(ex,'v9_'+name,21910000+i*10000,80)
            path=DIR/'panels'/(name+'.json')
            require(not path.exists(),'unexpected unit panel')
            save_json(path,panel)
            panels[name]=panel['sha256']
        save_json(dst,dict(panels=panels))
    ex=Exclusions()
    proto=read(DIR/'protocol.json')
    for path,h in proto['historical_inventory'].items():
        require(sha(ROOT/path)==h,'historical panel changed')
    for name in list(proto['panels'])+list(UNIT):
        for c in panel_for(name)['cases']:
            ex.add(c)
    print('Distinct cases / native seeds / configurations',len(ex.ids),len(ex.seeds),len(ex.configs))

def cli():
    from .upper import query
    s={'type':'object','properties':{'skill':{'type':'string','enum':list(BASE_NEURAL_SKILLS_V9)}},
       'required':['skill'],'additionalProperties':False}
    print(query('v9_runtime','Synthetic check only. Choose sk_focus_fire. JSON only. No tools.',s,folder=DIR/'preflight'))

if __name__=='__main__':
    {'freeze':freeze,'cli':cli}[sys.argv[1]]()
