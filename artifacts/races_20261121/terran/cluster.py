from policy3 import TeamPolicy as Base
class TeamPolicy(Base):
    def __init__(self):
        super().__init__()
        self.layout='cluster'
