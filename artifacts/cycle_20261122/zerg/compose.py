"""Cross the opening hand-off with the independently frozen action layer."""
from salvo import Salvo
from rendezvous import Rendezvous
from fitted import Choice
class Combined:
    needs_base=False
    def __init__(self,name):
        kind=name.split('_')[1]
        if kind=='salvorelay':self.actor=Salvo('salvo_edge_17')
        elif kind=='endrelay':self.actor=Choice('trained_end_17')
        elif kind=='gaterelay':
            from macro_gate import Gate
            self.actor=Gate('gate_small_17')
        else:raise ValueError(kind)
        self.actor.base=Rendezvous('relay_relay')
    def act(self,s,old):return self.actor.act(s,old)
