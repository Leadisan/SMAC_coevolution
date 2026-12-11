from safety_fire import TeamPolicy as Native
class TeamPolicy(Native):
    def __init__(self):
        super().__init__();self.kind='any'
