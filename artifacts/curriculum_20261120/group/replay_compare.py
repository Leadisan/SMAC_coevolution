"""Compare native weapon cycles, losses and primary/secondary role execution by scenario."""
from collections import Counter
from pathlib import Path
from statistics import mean
import sys
from native_groups import HERE,read,write

def actual(folder,loops=None):
    r=read(folder/'result.json'); a=read(folder/'replay_metrics.json'); role=r['binding']
    side=a['player_own_view']; f=side['u']['window']; e=side['e']['window']; follow=side['u']['followup']
    fr,sp,pr=role['front'],role['cover'],role['primary']; dec,sec=role['decoy'],role['secondary']
    return {'team_attacks':sum(f['shots'].values()),'enemy_attacks':sum(e['shots'].values()),
            'directed_core_on_primary':sum(f['directed_shots'].get(x+'>'+pr,0) for x in role['core']),
            'confirmed_cover_on_primary':f['directed_shots'].get(sp+'>'+pr,0),
            'front_shots_in':f['shots'].get(fr,0),'front_shots_next6':follow['shots'].get(fr,0),
            'secondary_order_loops_on_decoy':e['orders_target_loops'].get(str(sec)+'>'+str(dec),0),
            'secondary_confirmed_fire_on_decoy':e['directed_shots'].get(str(sec)+'>'+str(dec),0),
            'all_confirmed_enemy_fire_on_core':sum(x for key,x in e['directed_shots'].items() if key.split('>')[1] in role['core']),
            'enemy_gross_loss':sum(e['loss'].values()),'team_gross_loss':sum(f['loss'].values()),
            'primary_loss':e['loss'].get(pr,0), 'front_loss':f['loss'].get(fr,0),'cover_loss':f['loss'].get(sp,0),
            'start':a['start'],'stop':a['stop'],'end':a['end'],'seed':r['seed']}
def analyze(phase):
    results={}
    for k in range(2,6):
        allarms=['tree'] if phase=='confirm' else ['focus','relay']+(['draw'] if k>=3 else [])
        for arm in allarms:
            rows=[]; clipped=[]; no_obs=0
            for base in sorted((HERE/'games'/phase/str(k)).glob('*/base')):
                alt=base.parent/arm
                if not (alt/'result.json').exists():continue
                curr=read(alt/'result.json')
                if curr['binding'] is None:
                    no_obs+=1;continue
                if not (base/'replay_metrics.json').exists() or not (alt/'replay_metrics.json').exists():continue
                x,y=actual(base),actual(alt)
                assert (x['start'],x['seed'])==(y['start'],y['seed'])
                if x['stop']!=y['stop']:
                    clipped.append(x['seed']);continue
                d={field:y[field]-x[field] for field in x if field not in ('seed','start','end','stop')}
                if x['end']!=y['end']:d.pop('front_shots_next6')
                rows.append({'seed':x['seed'],'arm':curr['used'],'step':curr['start'],'binding':curr['binding'],
                             'changes':sum(z['orders']!=z['original'] for z in curr['trace']),
                             'native_roles':[z['role'] for z in curr['trace'] if z['role']],'base':x,'candidate':y,'delta':d})
            if not rows:continue
            focus=subset=[r for r in rows if r['changes']]
            draw=[r for r in rows if any(s.startswith('draw_') for s in r['native_roles'])]
            relay=[r for r in rows if 'cover_move' in r['native_roles']]
            agg={f:round(mean(r['delta'][f] for r in rows if f in r['delta']),3) for f in rows[0]['delta']}
            results[f'{k}_{arm}']={'audited_equal_window':len(rows),'clipped_omitted':clipped,'untriggered':no_obs,'changed':len(focus),
                'movements_draw':len(draw),'draw_with_secondary_attacking_decoy':sum(r['candidate']['secondary_confirmed_fire_on_decoy']>0 for r in draw),
                'draw_with_more_secondary_fire_on_decoy':sum(r['delta']['secondary_confirmed_fire_on_decoy']>0 for r in draw),
                'draw_with_more_secondary_target_time':sum(r['delta']['secondary_order_loops_on_decoy']>0 for r in draw),
                'movements_relay':len(relay),'relay_cover_confirmed_attack':sum(r['candidate']['confirmed_cover_on_primary']>0 for r in relay),
                'mean_deltas':agg,'cases':rows}
    write(HERE/f'replay_comparison_{phase}.json',results)
    for key,z in results.items():
        print(key,z['audited_equal_window'],z['movements_draw'],z['draw_with_more_secondary_fire_on_decoy'],z['movements_relay'],z['relay_cover_confirmed_attack'],z['mean_deltas']['enemy_attacks'])
if __name__=='__main__':analyze(sys.argv[1])
