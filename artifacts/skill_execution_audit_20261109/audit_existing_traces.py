"""Read-only posthoc movement checks; no new simulation or policy changes."""
import hashlib
import json
import math
from pathlib import Path
import statistics

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / 'artifacts/skill_evolution/round3_v1_20261109/screen/cooldown_kite/events.jsonl'


def audit():
    observations, steps, windows = {}, {}, []
    with SOURCE.open() as stream:
        for line in stream:
            event = json.loads(line)
            key = (event.get('episode'), event.get('step'))
            if event['event'] == 'skill_observation':
                observations[key] = event['payload']['state']
            elif event['event'] == 'step':
                steps[key] = event
            elif event['event'] == 'skill_step' and event['round3_router']['window']:
                windows.append(event)
    rows = []
    for event in windows:
        episode, step = event['episode'], event['step']
        before = observations[(episode, step)]
        after = observations.get((episode, step + 1))
        window = event['round3_router']['window']
        # Runner emits the transition with its incremented step counter.
        transition = steps[(episode, step + 1)]
        assert transition['game_loop'] == before['game_loop']
        assert transition['actions'] == window['selected_actions']
        for actor, facts in window['execution_facts']['moves'].items():
            feedback = transition['feedback']['actors'][actor]
            assert feedback['submission'] == 'accepted'
            assert feedback['command']['kind'] == 'move'
            row = dict(episode=episode, step=step, actor=actor,
                       next_observation_available=after is not None,
                       command_accepted=True)
            if after is not None:
                assert after['game_loop'] - before['game_loop'] == 8
                unit_before, unit_after = before['allies'][actor], after['allies'][actor]
                row['alive_next'] = unit_after['alive']
                if unit_after['alive']:
                    start, end = unit_before['position'], unit_after['position']
                    predicted = facts['predicted_destination']
                    direction = [v - u for u, v in zip(start, predicted)]
                    length = math.hypot(*direction)
                    assert length > 0
                    row.update(
                        start=start, end=end, predicted_destination=predicted,
                        displacement=math.dist(start, end),
                        forward_projection=sum((e-s)*d for e,s,d in zip(end,start,direction))/length,
                        prediction_error=math.dist(end, predicted),
                        target_visible_next=facts['target'] in after['visible_enemies'])
                    if row['target_visible_next']:
                        relation = after['relations'][actor].get(facts['target'], {})
                        row['target_legal_in_range_next'] = (
                            relation.get('smac_attack_available') is True
                            and relation.get('in_weapon_range') is True)
            rows.append(row)
    measurable = [r for r in rows if 'displacement' in r]
    visible = [r for r in measurable if r['target_visible_next']]
    return {
        'source': str(SOURCE.relative_to(ROOT)),
        'source_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        'semantics': {
            'unit': 'one controlled unit over one 8-loop transition; not independent games',
            'threshold': '0.05 world units, descriptive near-stationary threshold only',
            'missing_target': 'unknown; not inferred dead or out of range',
            'scope': 'Observed displacement and target availability; no causal damage reduction estimate',
            'causes': 'Movement discrepancies alone do not identify collision, pathing, acceleration or order causes',
        },
        'summary': {
            'unit_move_steps': len(rows),
            'next_observation_available': sum(r['next_observation_available'] for r in rows),
            'alive_measurable_steps': len(measurable),
            'displacement_gt_0_05': sum(r['displacement'] > .05 for r in measurable),
            'forward_projection_gt_0_05': sum(r['forward_projection'] > .05 for r in measurable),
            'forward_projection_nonpositive': sum(r['forward_projection'] <= 0 for r in measurable),
            'prediction_error_median': statistics.median(r['prediction_error'] for r in measurable),
            'target_visible_next': len(visible),
            'target_legal_in_range_next': sum(r['target_legal_in_range_next'] for r in visible),
        },
        'rows': rows,
    }


if __name__ == '__main__':
    print(json.dumps(audit(), ensure_ascii=False, indent=2))
