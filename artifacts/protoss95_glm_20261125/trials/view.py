"""Print a compact per-beat view of one recorded game. Usage: view.py split arm index [from] [to]"""
import sys
import lib

split, arm, index = sys.argv[1], sys.argv[2], int(sys.argv[3])
lo = int(sys.argv[4]) if len(sys.argv) > 4 else 0
hi = int(sys.argv[5]) if len(sys.argv) > 5 else 10 ** 6
ACT = {0: '--', 1: '停', 2: '北', 3: '南', 4: '东', 5: '西'}


def name(action):
    return ACT[action] if action < 6 else 'A' + str(action - 6)


def unit(key, u, action=None):
    order = '' if action is None else '>' + name(action)
    return '%s%s%d@%.1f,%.1f%s' % (key, lib.NAME[u[0]], u[2] + u[3], u[1][0], u[1][1], order)


g = lib.game(split, arm, index)
print(g['split'], arm, index, 'seed', g['roster']['seed'], g['roster']['comp'],
      'dispersed' if g['roster']['dispersed'] else 'clustered', 'diam', g['roster']['diameter'],
      '->', g['outcome'], g['steps'], 'steps', g['info'])
for r in g['rows']:
    if not lo <= r['step'] <= hi:
        continue
    mine = ' '.join(unit(k, u, r['actions'][int(k[1:])]) for k, u in r['allies'].items())
    foes = ' '.join(unit(k, u) for k, u in r['visible_enemies'].items())
    changed = ['u%d:%s>%s' % (i, name(r['p0'][i]), name(a)) for i, a in enumerate(r['actions']) if a != r['p0'][i]]
    print('t%3d ME %s' % (r['step'], mine))
    print('     FOE %s   changed:%s' % (foes, ' '.join(changed) if changed else '-'))
