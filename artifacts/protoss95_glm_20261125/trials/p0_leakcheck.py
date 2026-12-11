"""Play several games in ONE process with the K0 module switched on and read G's process-wide state after every game.

  p0_leakcheck.py <count>
The forward model keeps its settings in library globals and the deployment keeps its configuration in a module-level
dict; both are shared by every game of a process. After each game they must equal the values G itself sets, and the
configuration must not have grown any key. Games come from sh1 (indices 1..count), played in the study's tmp directory.
"""
import ctypes
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'skills'))
import gdemo  # noqa: E402  frozen-arm check and the in-process match used by the demonstration sampler
import opening_config  # noqa: E402
import p0_intercept_k0  # noqa: E402
from p0_intercept import VIOLATIONS  # noqa: E402
from confirmation import reuse  # noqa: E402

GLOBALS = dict(glm_threshold=-1.0, glm_length=64.0, glm_w_hp=.78, glm_w_shots=.35, glm_w_change=1.75)


def main(count):
    gdemo.frozen()
    lib = ctypes.CDLL(str(HERE.parent / 'skills' / 'fm' / 'combat_glm2.so'))
    manifest = gdemo.n.read(gdemo.n.manifest('sh1'))
    tmp = HERE / 'tmp' / 'p0_leakcheck'
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    lines, first, bad = [], None, 0
    with reuse():
        for k in range(count):
            record = manifest['episodes'][k]
            folder = tmp / str(record['sc2_seed'])
            folder.mkdir()
            team = p0_intercept_k0.TeamPolicy(p0_intercept_k0.G_VARIANT + '|p0=on')
            try:
                gdemo.play(record, manifest['env_args'], folder, team)
            finally:
                shutil.rmtree(folder, ignore_errors=True)
            values = {name: ctypes.c_double.in_dll(lib, name).value for name in GLOBALS}
            config = {key: repr(value) for key, value in opening_config.CONFIG.items()}
            state = sorted(opening_config.STATE)
            if first is None:
                first = config
            ok = all(values[name] == want for name, want in GLOBALS.items()) and config == first and not any('p0' in key.lower() for key in config)
            bad += not ok
            viol = [sum(r['viol'][v] for r in team.contract.finished) for v in VIOLATIONS]
            lines.append('game %d: seed %d  forward-model globals %s  config keys %s%s  state keys %s  triggers %d  E1-E5/mask %s  %s'
                         % (k + 1, record['sc2_seed'], {n: values[n] for n in GLOBALS}, sorted(config), ' (unchanged)' if config == first else ' CHANGED',
                            state, len(team.contract.finished), viol, 'OK' if ok else 'LEAK'))
    lines.append('leak check: %d games in one process; forward-model globals equal G\'s own settings after every game and the configuration never changed: %s'
                 % (count, 'YES' if bad == 0 else 'NO (%d)' % bad))
    text = '\n'.join(lines)
    print(text)
    (HERE / 'p0_k0_leakcheck.txt').write_text(text + '\n')
    assert bad == 0


if __name__ == '__main__':
    main(int(sys.argv[1]))
