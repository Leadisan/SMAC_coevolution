from pathlib import Path
import json,time
from audit import S,DEST,manifest,available,build
from report import main
def ready():
    for st in ['V','X']:
        for i,e in enumerate(manifest(st),1):
            g=e['episode_config']['team_gen']['ally_team']
            if 'stalker' not in g or (st=='X' and 'colossus' in g):continue
            for a in (['each_choice','first_choice'] if st=='V' else ['archive','each_choice']):
                if not available(S,st,a,i):return False
    return True
if __name__=='__main__':
    while not ready():time.sleep(10)
    d=build(True);(DEST/'trajectory_results.json').write_text(json.dumps(d,indent=2));main()
    for q in ['partial.json','progress.log']:
        (DEST/q).unlink(missing_ok=True)
