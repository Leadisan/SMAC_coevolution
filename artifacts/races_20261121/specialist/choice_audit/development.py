"""Use only the 72 D episodes. Review the earlier edge-only native intervention that motivated a new stopping rule."""
from audit import *
def survey():
    st='D';arm='edge_natural';all_rows=[]
    for i in range(1,73):
        row=compare(st,i,'four_unit',arm,S,P,False)
        # Keep only the first divergence with precisely one Stalker changing a move to stop
        # in actual firing range, with a ready/soon-ready weapon. Later actions are those
        # of the two full D policies and can differ: they are not a single-order clamp.
        if len(row['actors'])!=1 or not row.get('single_changed_actor') or not row['actors'][0]['native_options'] or row['actors'][0]['cd']>8:continue
        all_rows.append(row)
    obj={'screened':72,'arm':arm,'eligible':len(all_rows),'groups':grouped(all_rows),'episodes':all_rows}
    (DEST/'D_mechanism.json').write_text(json.dumps(obj,indent=2))
    print(obj['groups']['all'])
if __name__=='__main__':survey()
