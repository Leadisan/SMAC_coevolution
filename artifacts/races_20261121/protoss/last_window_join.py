"""Re-use the frozen ranged survivor skill after the new team deployment reaches its trigger."""
from pathlib import Path
import sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE));sys.path.insert(0,str(HERE.parent/'specialist'))
import solo_window,giant_cover_switch
class TeamPolicy(solo_window.TeamPolicy):
    def __init__(self,variant):
        super().__init__('solo_edge');self.base=giant_cover_switch.TeamPolicy('giant_cover_switch')
