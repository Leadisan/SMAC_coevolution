"""Identity controller for native archive parity testing."""
class TeamPolicy:
    def __init__(self,variant):
        assert variant=='identity'
    def act(self,payload,base_actions):
        return base_actions
