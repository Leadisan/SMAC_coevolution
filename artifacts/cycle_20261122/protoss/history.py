"""Resolve actually executed training components from the four allowed archival development sets."""
from study import *
ARCHIVE_SPLITS=('D','V','X','Y')
COVER=native.read(OLD/'cover_model.json')

def archived(s,i,kind,full=False):
    assert s in ARCHIVE_SPLITS and kind in ('original','expanded');m=native.read(OLD/f'manifests/{s}.json');ep=m['episodes'][i-1];types=ep['episode_config']['team_gen']['ally_team'];giant='colossus' in types
    if s=='Y' and giant:return
    if giant:a='covered_blend'
    elif s in ('X','Y'):a=('four_unit' if s=='X' else 'learned_cover') if kind=='original' else 'supported_cover'
    elif kind=='original':a='four_unit'
    else:
        row=COVER['rows'][s][i-1];assert row['scene']==i;f=row['features'];a='tether' if f and f['own_cd']<=8 and 1<=f['available_support']<=2 else 'four_unit'
    v=fetch(s,a,i,full,OLD)
    if not v and a=='covered_blend':v=fetch(s,a,i,full,SPEC)
    return v

def allrows(kind='expanded',full=False):
    for s in ARCHIVE_SPLITS:
        m=native.read(OLD/f'manifests/{s}.json')
        for i in range(1,len(m['episodes'])+1):
            v=archived(s,i,kind,full)
            if v:yield s,i,v
