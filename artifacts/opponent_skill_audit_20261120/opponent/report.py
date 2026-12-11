"""Recompute the offline order audit and the first four-decision contact window per game."""
from collections import Counter
from hashlib import sha256
import gzip
import json
from pathlib import Path
import sys
import mpyq

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
EVAL = ROOT/'artifacts/vision_advance_20261120/eval'
MAP = ROOT/'smacv2/smacv2/env/starcraft2/maps/SMAC_Maps/32x32_flat.SC2Map'
sys.path.insert(0, str(ROOT / "artifacts/vision_command_20261120/eval"))
from casualties import deaths


def read(path):
    return json.loads(path.read_text())


def casualty_evidence(game, counts):
    first = game["first_loss"]
    loss_loop = first["loop"]
    events = deaths(game["split"], "split_muster", game["index"])
    assert events[0]["loop"] == loss_loop
    allies = first["allied_loss"]
    side = "simultaneous" if allies and first["enemy_loss"] else "allied_first" if allies else "enemy_first"
    counts[side] += 1
    record = {"side": side, "first_loop": loss_loop}
    if side == "allied_first":
        source_sets = {ally: set() for ally in allies}
        for frame in game["frames"]:
            for loop, enemy, ally in frame["confirmed"]:
                if ally in source_sets and loss_loop - 16 <= loop < loss_loop:
                    source_sets[ally].add(enemy)
        maximum = max(map(len, source_sets.values()))
        counts["allied_first_two_sources_last_16_loops"] += maximum >= 2
        counts["allied_first_three_sources_last_16_loops"] += maximum >= 3
        record["observed_direct_shooters_last_16_loops"] = {a: sorted(v) for a,v in source_sets.items()}
    if side == "enemy_first":
        nxt = next((event["loop"] for event in events if event["side"] == "friendly"), None)
        record["first_own_death_delay_loops"] = nxt - loss_loop if nxt is not None else None
        counts["enemy_first_then_own_death_within_32_loops"] += nxt is not None and nxt - loss_loop <= 32
    return record


def main():
    mpq=mpyq.MPQArchive(str(MAP)); script=mpq.read_file('MapScript.galaxy'); lines=script.decode('utf-8-sig').splitlines()
    (HERE/'MapScript_excerpt.txt').write_text('\n'.join(f'{i:02d}  {lines[i-1]}' for start,end in [(44,54),(59,62),(67,76),(80,83),(88,91)] for i in range(start,end+1))+'\n')
    mpq_info={'map_sha256':sha256(MAP.read_bytes()).hexdigest(),'script_sha256':sha256(script).hexdigest(),'custom_ai':mpq.read_file('CustomAI').decode().strip(),'map':str(MAP.relative_to(ROOT))}
    stats=Counter(); orders=Counter(); first=Counter(); precontact=Counter(); groups={}; cases=[]; timelines={}; nframes=0
    casualty_groups = {"win": Counter(), "loss": Counter()}
    for file in sorted((HERE/'games').glob('*.json.gz')):
        data=json.load(gzip.open(file,'rt'));seed=data['seed']; seq=data['frames'];nframes+=len(seq)
        d=EVAL/'games'/data['split']/'split_muster'/f"{data['index']:03}"; p=d/str(read(d/'completion.json')['attempt']);original=read(p/'result.json')['episode']
        win=original['outcome']=='win'; clean=win and original['info']['dead_allies']==0
        assert original['replay_sha256']==data['replay_sha256'] and original['sc2_seed']==seed
        stats['games']+=1;stats['wins']+=win;stats['flawless']+=clean
        first_evidence = casualty_evidence(data, casualty_groups[data['outcome']])
        orders.update(data['order_stats']);stats['games_with_persistent_nonnearest']+=bool(data['order_stats'].get('persistent_target_currently_farther'))
        for o in data['first_orders'].values():
            first['n_units']+=1;first['nearest_current']+=o['nearest']; first[f"loop_{o['loop']}"]+=1
            if o['loop']==8: first['loop8_nearest']+=o['nearest']
            if o['loop']<8: first['preloop8_nearest']+=o['nearest']
        i=next((idx for idx,w in enumerate(seq) if w['fired']),None)
        if i is None or len(seq)<i+4:
            stats['no_four_step_horizon']+=1;continue
        window=seq[i:i+4]; firers={a for w in window for a in w['fired']}; receipts=[(l,e,a) for w in window for l,e,a in w['confirmed']];victims={a for l,e,a in receipts}; shots=Counter(a for l,e,a in receipts)
        # Every source with a detected weapon reset in each window had an order-stable target witness.
        # Individual projectile impacts, splash recipients and ambiguous changing orders remain separate.
        every=all(set(w['fired'])=={e for _,e,_ in w['confirmed']} for w in window)
        start=window[0]; through=window[-1]['loop']+8
        equal_at_start=start['alive']==[5,5]; precontact['equal_start']+=equal_at_start
        if not equal_at_start:continue
        precontact['all_sources_attributed']+=every;precontact['any_unknown']+=not every
        counts={'all':'all','sources':'distinct_enemy_firers_'+('1_2' if len(firers)<=2 else '3_5')}
        aim=start['enemy_targets']; declared={a for _,a in aim}
        if len(aim)==5:
            counts['orders']='five_enemies_aim_at_'+str(len(declared))+'_allies'
        if every:
            counts['named']='observed_allies_targeted_'+str(len(victims))
            changed='1_2' if len(firers)<=2 else '3_5';recipient='1' if len(victims)==1 else '2' if len(victims)==2 else '3_5'
            counts['joint']='firers_'+changed+'_targeted_'+recipient
        for key in counts.values():
            c=groups.setdefault(key,Counter());c['games']+=1;c['wins']+=win;c['clean_wins']+=clean;c['allied_deaths_final']+=original['info']['dead_allies'];
        cases.append({'seed':seed,'split':data['split'],'index':data['index'],'outcome':data['outcome'],'step':start['step'],'firing_enemies':sorted(firers),'stable_order_targets':sorted(victims),'stable_launch_events_by_target':dict(shots),'all_sources_witnessed':every,'dead_allies_final':original['info']['dead_allies'],'first_casualty':data['first_loss'],'first_casualty_evidence':first_evidence})
        if seed in (120100002,120100003):
            loss=data['first_loss']; idx=(loss['loop']-3)//8
            receipts=[w for w in seq if idx-3<=w['step']-1<=idx];timelines[seed]=dict(opening=data['first_orders'],first_loss=loss,persistent=data['examples'],before_first_casualty=receipts)
    if stats['games']!=256 or stats['wins']!=195 or nframes!=16500:
        raise RuntimeError(('Incomplete corpus',stats,nframes))
    result=dict(map=mpq_info,game_observer_sha256=sha256((HERE/'observe.py').read_bytes()).hexdigest(),game_count=stats,decision_frames=nframes,order_counts=orders,first_enemy_orders=first,contact_window=precontact,groups=groups,examples=timelines,method='Decision observations at 2+8*(step-1); game-loop samples at unit frequency between decisions. First four consecutive decision windows from the first enemy cooldown reset; only 5+5 live at window start. Detected firing counts distinct enemies with CD reset, target witness requires the same first Attack(23) order before and after. Observed target is distinct from actual damage/impact. Descriptive outcome groups.',cases=cases)
    result['first_casualty_by_outcome'] = casualty_groups
    (HERE/'summary.json').write_text(json.dumps(result,separators=(',',':'))+'\n')
    print(stats,nframes,orders,first,precontact);print('groups',groups)

if __name__=='__main__':main()
