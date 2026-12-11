"""G-10: CPU public-state regressions; never launches SC2 or training.

Real frozen controllers are used for parity. Mechanism tests fix only their
legal baseline proposal to isolate the four new intervention switches.
"""
from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path('/home/ubuntu/yunpan/RSI-STAR')
HERE = Path(__file__).resolve().parent
LOGS = HERE / 'g10_logs'
TEMP = ROOT / '.tmp_tz90'
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
os.environ['TMPDIR'] = str(TEMP)
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
sys.dont_write_bytecode = True
for path in (ROOT, ROOT / 'SMAC_skills/skills', HERE):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from artifacts.protoss95_glm_20261125.rl_v3.fm_runtime import legal_mask, validate_actions
from artifacts.protoss95_glm_20261125.rl_v3.g6_fixtures import state
from artifacts.tz90_20261129.policies import make_policy

# The read-only legacy package configures its own on-data-disk TMPDIR at import.
# Restore this suite's explicit isolation after all imports, without editing it.
os.environ['TMPDIR'] = str(TEMP)
tempfile.tempdir = str(TEMP)

BASE = 'medfix=conflict_only,spreadfix=intercept,fm=off'
ALL_ON = 'firstkill=on,save_marine=on,med_prio=marine_save,spread_cohere=on'
METRICS = {'parity_unit_commands': 0, 'no_med_unit_commands': 0,
           'synthetic_native_games': 0, 'sc2_games': 0, 'gpu_training': 0}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def controller(variant=''):
    return make_policy('terran', 't_v3:' + variant)


def legal_base(s):
    mask = legal_mask(s)
    result = []
    for i in range(5):
        if mask[i, 0]:
            result.append(0)
        else:
            attacks = [a for a in range(6, 11) if mask[i, a]]
            result.append(attacks[0] if attacks else 1)
    return result


def isolated(variant, s, orders, spread=False):
    """Exercise real v3 composition on an explicitly frozen legal proposal."""
    validate_actions(orders, legal_mask(s))
    policy = controller(variant)
    policy.inner.inner.is_spread = spread
    policy.inner.inner.has_med = any(u.get('alive') and u.get('unit_type_id') == 54
                                   for u in s['allies'].values())
    before = deepcopy(s)
    with patch.object(policy.inner, 'act', return_value=(orders.copy(), 'combat')):
        result, tag = policy.act(s, orders.copy())
    if s != before:
        raise AssertionError('new intervention mutated public input state')
    validate_actions(result, legal_mask(s))
    return result, policy


def moved_endpoint(s, unit, action):
    origin = s['allies'][unit]['position']
    target = s['movement_candidates'][unit][str(action)]['destination']
    distance = math.dist(origin, target)
    speed = 1.25 if s['allies'][unit]['unit_type_id'] == 54 else 1.125
    scale = min(distance, speed) / distance
    return [a + (b-a)*scale for a, b in zip(origin, target)]


class TerranV3Tests(unittest.TestCase):
    def test_registry_defaults_and_no_forward_model(self):
        p = controller()
        self.assertTrue(p.needs_base)
        self.assertEqual(p.inner.cfg['medfix'], 'conflict_only')
        self.assertEqual(p.inner.cfg['spreadfix'], 'intercept')
        self.assertIsNone(p.inner.fm)
        for key in ('firstkill', 'save_marine', 'med_prio', 'spread_cohere'):
            self.assertEqual(p.cfg[key], 'off')

    def test_all_off_real_baseline_multistep_parity(self):
        formations = [
            [(48,8,8,30),(51,8,9,100),(48,9,8,20),(54,7,8)],
            [(51,14,8,100),(48,5,8,30),(48,6,9,20),(54,6,8)],
            [(48,8,8,20),(51,9,8,90),(48,9,9,30),(54,7,8),(54,7,9)],
            [(48,14,8,20),(51,5,8,90),(48,6,9,30),(54,6,8),(54,6,9)],
            [(48,8,8),(51,9,8),(48,9,9),(51,8,10),(48,8,9)],
            [(48,14,8,20),(51,5,8,80),(48,6,9,0),(51,7,8,80)],
        ]
        for rows in formations:
            with self.subTest(rows=rows):
                old = make_policy('terran', 't_v2:' + BASE)
                new = controller(BASE + ',firstkill=off,save_marine=off,med_prio=off,spread_cohere=off')
                for t in range(7):
                    foes = [] if t == 0 else [(48,12+t*.08,8,35),(51,13,10,110),(54,14,9)]
                    s = state('terran', own=rows, foes=foes, step=t)
                    for i, u in enumerate(s['allies'].values()):
                        if u['alive']:
                            u['weapon_cooldown_loops'] = float((t*7+i*3) % 24)
                            u['health_lost_since_previous_decision'] = 2. if t % 3 == 1 else 0.
                    base = legal_base(s)
                    a, _ = old.act(deepcopy(s), base.copy())
                    b, _ = new.act(deepcopy(s), base.copy())
                    self.assertEqual(a, b)
                    validate_actions(b, legal_mask(s))
                    METRICS['parity_unit_commands'] += 5

    def test_all_switches_no_med_real_baseline_parity(self):
        for rows in (
            [(48,8,8,10),(48,8,9,15),(51,9,8,80),(51,9,9),(48,7,9)],
            [(51,14,8),(48,5,8,10),(48,6,9,15),(51,6,8),(48,7,9)],
            [(48,8,8,0),(51,9,8,80),(51,7,9,30)],
        ):
            old = make_policy('terran', 't_v2:' + BASE)
            new = controller(ALL_ON)
            for t in range(6):
                s = state('terran', own=rows,
                          foes=[(48,12,8,5),(51,13,9),(48,12,10)], step=t)
                base = legal_base(s)
                expected = old.act(deepcopy(s), base.copy())[0]
                actual = new.act(deepcopy(s), base.copy())[0]
                self.assertEqual(actual, expected)
                validate_actions(actual, legal_mask(s))
                METRICS['no_med_unit_commands'] += 5

    def test_dead_last_med_forces_zero_intervention(self):
        s = state('terran', own=[(48,8,8,10),(51,8,9,90),(54,7,8,0)],
                  foes=[(48,12,8,11),(51,12,9)])
        orders = [7,7,0,0,0]
        actual, _ = isolated(ALL_ON, s, orders, spread=True)
        self.assertEqual(actual, orders)

    def test_firstkill_focus_and_reserve_without_extra_shooter(self):
        s = state('terran', own=[(48,8,8),(48,8,8.5),(48,8,9),(54,7,8)],
                  foes=[(51,12,8),(48,12,9,11)])
        actual, _ = isolated('firstkill=on', s, [6,6,6,1,0])
        self.assertEqual(actual[:3].count(7), 2)
        self.assertEqual(actual[:3].count(6), 1)
        self.assertEqual(actual[3:], [1,0])

    def test_firstkill_preserves_moves_and_never_invents_attack(self):
        s = state('terran', own=[(48,8,8),(48,3,8),(54,7,8)],
                  foes=[(51,12,8),(48,12,9,5)])
        actual, _ = isolated('firstkill=on', s, [5,4,1,0,0])
        self.assertEqual(actual[:2], [5,4])
        self.assertFalse(legal_mask(s)[1, 7])

    def test_kill_time_never_counts_retreating_legal_shooter(self):
        s = state('terran', own=[(48,8,8),(54,7,8)], foes=[(48,12,8,6)])
        p = controller('firstkill=on')
        mask = legal_mask(s)
        shooters = {'u0': s['allies']['u0']}
        self.assertTrue(mask[0, 6])  # Legality alone is not actual participation.
        self.assertEqual(p._kill_beats(s,'e0',shooters,[6,1,0,0,0],mask),0)
        self.assertTrue(math.isinf(p._kill_beats(s,'e0',shooters,[5,1,0,0,0],mask)))
        # An approaching command may contribute later, never as a current shot.
        self.assertEqual(p._kill_beats(s,'e0',shooters,[4,1,0,0,0],mask),1)
        for move in (4,5):
            actual, _ = isolated('firstkill=on',s,[move,1,0,0,0])
            self.assertEqual(actual[0],move)

    def test_save_marine_limits_one_and_moves_toward_med(self):
        s = state('terran', own=[(48,8,8,10),(48,8,9,15),(54,6.5,8),(51,7,9)],
                  foes=[(48,12,8),(48,12,10)])
        actual, _ = isolated('save_marine=on,save_max_units=1', s, [6,6,6,6,0])
        moved = [i for i in (0,1) if actual[i] in (2,3,4,5)]
        self.assertEqual(moved, [0])
        end = moved_endpoint(s, 'u0', actual[0])
        origin = s['allies']['u0']['position']
        self.assertGreater(math.dist(end, s['visible_enemies']['e0']['position']), 4.)
        self.assertLessEqual(math.dist(end,s['allies']['u2']['position']),
                             math.dist(origin,s['allies']['u2']['position']))
        self.assertEqual(actual[1], 6)

    def test_save_does_not_overrule_only_ready_finisher(self):
        s = state('terran', own=[(48,8,8,10),(48,8,9,45,50),(54,6.5,8)],
                  foes=[(48,12,8,5),(48,12,10)])
        actual, _ = isolated('save_marine=on', s, [6,6,6,0,0])
        self.assertEqual(actual[0], 6)

    def test_save_retreating_teammate_is_not_an_alternative_finisher(self):
        s = state('terran', own=[(48,8,8,10),(48,8,9,15),(54,6.5,8)],
                  foes=[(48,12,8,5),(48,12,10)])
        self.assertTrue(legal_mask(s)[1,6])
        actual, _ = isolated('save_marine=on',s,[6,5,6,0,0])
        # u1 could legally fire but its actual command is retreat: retain u0.
        self.assertEqual(actual[0],6)
        self.assertIn(actual[1],(2,3,4,5))

    def test_save_two_unit_budget_preserves_last_actual_finishing_shot(self):
        s = state('terran', own=[(48,8,8,10),(48,8,9,15),(54,6.5,8)],
                  foes=[(48,12,8,5),(48,12,10)])
        actual, _ = isolated('save_marine=on,save_max_units=2',s,[6,6,6,0,0])
        self.assertEqual(sum(a in (2,3,4,5) for a in actual[:2]),1)
        self.assertEqual(actual[:2].count(6),1)
        self.assertEqual(actual[1],6)  # Earlier rescue removed u0's firing duty.

    def test_save_keeps_order_without_improving_legal_move(self):
        s = state('terran', own=[(48,8,8,10),(54,7,8)], foes=[(48,12,8)])
        s['movement_candidates']['u0'] = {'4': s['movement_candidates']['u0']['4']}
        actual, _ = isolated('save_marine=on', s, [6,6,0,0,0])
        self.assertEqual(actual[0], 6)

    def test_save_threshold_and_no_med_in_reach(self):
        s = state('terran', own=[(48,8,8,25),(54,7,8)], foes=[(48,12,8)])
        actual, _ = isolated('save_marine=on,save_hp=22', s, [6,6,0,0,0])
        self.assertEqual(actual[0], 6)
        s = state('terran', own=[(48,8,8,10),(54,1,1)], foes=[(48,12,8)])
        actual, _ = isolated('save_marine=on', s, [6,1,0,0,0])
        self.assertEqual(actual[0], 6)

    def test_med_prio_critical_marine_and_two_med_deduplication(self):
        for second in (False, True):
            rows = [(48,8,8,20),(51,8,9,90),(54,7,8)]
            if second:
                rows.append((54,7,9))
            s = state('terran', own=rows, foes=[(48,12,8)])
            orders = [6,6,7,7 if second else 0,0]
            actual, _ = isolated('med_prio=marine_save', s, orders)
            heals = [actual[i] for i in ((2,3) if second else (2,)) if actual[i] >= 6]
            self.assertIn(6, heals)
            self.assertEqual(len(set(heals)), len(heals))
            self.assertEqual(actual[:2], orders[:2])

    def test_med_prio_preserves_useful_heal_and_idle_rear_position(self):
        s = state('terran', own=[(48,10,8),(51,10,10),(54,12,9)], foes=[(48,15,9)])
        actual, _ = isolated('med_prio=marine_save', s, [1,1,1,0,0])
        self.assertEqual(actual[2], 5)
        end = moved_endpoint(s, 'u2', actual[2])
        self.assertLess(end[0], s['allies']['u2']['position'][0])
        s = state('terran', own=[(48,10,8,35),(51,10,10),(54,9,9)], foes=[(48,15,9)])
        actual, _ = isolated('med_prio=marine_save', s, [1,1,6,0,0])
        self.assertEqual(actual[2], 6)

    def test_spread_cohere_isolated_marauder_returns_to_core(self):
        s = state('terran', own=[(51,14,8),(48,8,8),(51,8,9),(54,8,8.5)],
                  foes=[(48,18,8),(48,18,10)])
        actual, _ = isolated('spread_cohere=on', s, [6,1,1,1,0], spread=True)
        self.assertEqual(actual[0], 5)
        end = moved_endpoint(s,'u0',actual[0])
        self.assertLess(math.dist(end,[8,8.5]), math.dist([14,8],[8,8.5]))

    def test_spread_cohere_compact_and_single_enemy_do_not_trigger(self):
        rows = [(51,14,8),(48,8,8),(51,8,9),(54,8,8.5)]
        s = state('terran', own=rows, foes=[(48,18,8),(48,18,10)])
        actual, _ = isolated('spread_cohere=on', s, [6,1,1,1,0], spread=False)
        self.assertEqual(actual[0], 6)
        s = state('terran', own=rows, foes=[(48,18,8)])
        actual, _ = isolated('spread_cohere=on', s, [6,1,1,1,0], spread=True)
        self.assertEqual(actual[0], 6)

    def test_combined_save_cannot_be_overwritten_by_firstkill(self):
        s = state('terran', own=[(48,8,8,10),(48,8,9,30),(51,8,10),(54,6.5,8)],
                  foes=[(51,12,8),(48,12,9,11)])
        actual, _ = isolated(ALL_ON, s, [6,6,6,6,0])
        self.assertIn(actual[0], (2,3,4,5))
        self.assertIn(actual[1], (6,7))
        self.assertIn(actual[2], (6,7))

    def test_hidden_enemy_metadata_not_used_and_output_legal(self):
        s = state('terran', own=[(48,8,8,15),(48,8,9),(51,8,10),(54,7,8)],
                  foes=[(48,12,8,12),(51,12,9),(54,14,9)])
        baseline = [6,6,6,6,0]
        expected, _ = isolated(ALL_ON, deepcopy(s), baseline)
        changed = deepcopy(s)
        changed['enemy_hidden_state'] = {'winner':'enemy','locked_target':'u0','hp':999}
        changed['final_outcome'] = 'win'
        for v in changed['visible_enemies'].values():
            v['weapon_cooldown_loops'] = 9876.
            v['energy'] = 0.
            v['orders'] = [{'target':'u0'}]
        actual, _ = isolated(ALL_ON, changed, baseline)
        self.assertEqual(actual, expected)

    def test_instances_and_variants_do_not_leak(self):
        rows = [(48,8,8,15),(48,8,9),(51,8,10),(54,7,8)]
        def sequence(p):
            result=[]
            for t in range(5):
                s=state('terran',own=rows,foes=[(48,12,8,12),(51,12,9)],step=t)
                result.append(p.act(s,legal_base(s))[0])
            return result
        expected=sequence(controller())
        sequence(controller(ALL_ON))
        self.assertEqual(sequence(controller()),expected)

    def test_invalid_variants_rejected(self):
        for variant in ('firstkill=yes','save_marine=1','med_prio=all','spread_cohere=maybe',
                        'save_hp=nan','save_hp=inf','save_hp=-1','save_max_units=-1',
                        'save_max_units=1.5','unknown=on','firstkill=on,firstkill=off',
                        'fm=on','medfix=all','spreadfix=off'):
            with self.subTest(variant=variant), self.assertRaises(ValueError):
                controller(variant)

    def test_native_python_import_and_no_torch_or_engine(self):
        python=ROOT/'SMAC_skills/sc2_skill_adapter/.venv/bin/python'
        code=('import sys; sys.path.insert(0,'+repr(str(ROOT))+'); '
              'from artifacts.tz90_20261129.policies import make_policy; '
              'p=make_policy("terran","t_v3:firstkill=on"); '
              'assert p.needs_base; assert "torch" not in sys.modules; '
              'assert "pysc2" not in sys.modules; print("native-import: OK; Torch=0; SC2=0")')
        result=subprocess.run([str(python),'-c',code],env=os.environ.copy(),
                              capture_output=True,text=True,timeout=30)
        self.assertEqual(result.returncode,0,result.stderr)
        self.assertIn('native-import: OK',result.stdout)
        METRICS['native_interpreter_import']=result.stdout.strip()

    def test_protected_sources_unchanged(self):
        before=json.loads((LOGS/'sources_before.json').read_text())
        self.assertEqual(len(before['protected']),66)
        for group in ('protected','existing_terran_and_interfaces'):
            for name,sha in before[group].items():
                self.assertEqual(digest(ROOT/name),sha,name)
        self.assertEqual(before['preexisting_historical_differences'],[])
        self.assertEqual(Path(os.environ['TMPDIR']),TEMP)
        self.assertTrue(sys.dont_write_bytecode)


def main():
    LOGS.mkdir(exist_ok=True)
    capture=io.StringIO()
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(TerranV3Tests)
    with redirect_stdout(capture),redirect_stderr(capture):
        result=unittest.TextTestRunner(stream=capture,verbosity=2).run(suite)
    (LOGS/'test_g10.log').write_text(capture.getvalue())
    before=json.loads((LOGS/'sources_before.json').read_text())
    after={group:{name:digest(ROOT/name) for name in before[group]}
           for group in ('protected','existing_terran_and_interfaces')}
    changed={group:[name for name in before[group] if before[group][name]!=after[group][name]]
             for group in after}
    proof={'before':before,'after':after,'changed':changed,'checked_protected':66}
    (LOGS/'sources_after.json').write_text(json.dumps(proof,indent=2)+'\n')
    summary={'tests_run':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),
             'skipped':len(result.skipped),'passed':result.wasSuccessful() and not result.skipped,
             'metrics':METRICS,'protected_changes':changed}
    (LOGS/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(capture.getvalue(),end='')
    print(json.dumps(summary,sort_keys=True))
    return 0 if summary['passed'] and not any(changed.values()) else 1


if __name__=='__main__':
    raise SystemExit(main())
