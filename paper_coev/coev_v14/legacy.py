"""Use exact V11 openings in the corresponding frozen V13 implementation."""
from paper_coev.coev_v13 import legacy
from paper_coev.coev_v13.legacy import FrozenOpening

def reference(s):return legacy.reference(s-1000)
def initial(s):return legacy.initial(s-1000)
def inputs(s):return legacy.inputs(s-1000)
