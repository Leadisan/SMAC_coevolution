from wedge import TeamPolicy as Controller
class TeamPolicy(Controller):
    def __init__(self):
        super().__init__()
        self.mode='protect'
