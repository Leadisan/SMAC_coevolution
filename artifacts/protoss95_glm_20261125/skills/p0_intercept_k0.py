"""K0: the rule baseline for the P0_INTERCEPT contract, wrapped around the frozen deployment G.

variant = "<G's variant>|p0=<on|off>"
With p0=off the module returns G's orders untouched (zero-difference regression).
With p0=on, while the contract is active 甲 and 乙 get K0's orders and the other units get G's orders:

  甲  not at the block point (farther than 0.6): the allowed move that ends closest to it;
      at the block point: attack e if allowed, otherwise stop.
  乙  ready and allowed to attack e: attack e; otherwise attack e if allowed;
      otherwise the allowed move that ends closest to e; if no move gets closer, stop.

G's orders for all five units and the contract's per-beat record are written into the telemetry under 'p0',
so a recorded game carries everything the capability table needs.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import support14  # noqa: E402  the frozen deployment G
from p0_intercept import DIRS, NEAR, P0InterceptContract, STEP, STOP, dist, observe, shift  # noqa: E402

G_VARIANT = 'hold=on|p_f_len=64|enroute=always|hold_muster=on|contact=1|combat=kite'


def k0(view, roles, allowed_a, allowed_b):
    """Executor K0: one order for 甲 and one for 乙, both inside the contract's allowed sets."""
    a, b, e = roles['a'], roles['b'], roles['e']
    u, w, foe = view['ally'][a], view['ally'][b], view['enemy'][e]
    hit = 6 + e
    if dist(u['pos'], roles['B']) > NEAR:
        moves = sorted(m for m in allowed_a if m in DIRS)
        if moves:
            order_a = min(moves, key=lambda m: (dist(shift(u['pos'], DIRS[m], STEP[u['type']]), roles['B']), m))
        else:
            order_a = hit if hit in allowed_a else STOP
    else:
        order_a = hit if hit in allowed_a else STOP
    if hit in allowed_b:
        order_b = hit
    else:
        moves = sorted(m for m in allowed_b if m in DIRS)
        best = min((dist(shift(w['pos'], DIRS[m], STEP[w['type']]), foe['pos']), m) for m in moves) if moves else None
        order_b = best[1] if best and best[0] < dist(w['pos'], foe['pos']) - .05 else STOP
    return order_a, order_b


def split_variant(variant):
    base, sep, flag = variant.rpartition('|p0=')
    if not sep or flag not in ('on', 'off'):
        raise ValueError('variant must end with |p0=on or |p0=off: ' + variant)
    return base, flag


class TeamPolicy:
    telemetry = {}

    def __init__(self, variant):
        base, flag = split_variant(variant)
        if base != G_VARIANT:
            raise ValueError('K0 is defined on top of the frozen deployment G only: ' + base)
        self.variant = variant
        self.on = flag == 'on'
        self.inner = support14.TeamPolicy(base)
        self.contract = P0InterceptContract()

    def act(self, payload, base_actions):
        orders = [int(x) for x in self.inner.act(payload, base_actions)]
        info = dict(on=0)
        if self.on:
            view = observe(payload['state'])
            out = self.contract.step(view, orders, k0)
            orders, info = out['orders'], out['info']
            self.contract.remember(view)
        self.telemetry = dict(self.inner.telemetry, p0=info)
        return orders
