"""Replace only the one/two-survivor phase; team opening and public memory remain champion's."""
from endgame import TeamPolicy as Endgame
from champ import TeamPolicy as Champion
class TeamPolicy(Endgame):
    def __init__(self):
        super().__init__()
        self.base=Champion()
