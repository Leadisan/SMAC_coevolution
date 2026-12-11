from protect import TeamPolicy as Base
from smooth_features import Filter
from pathlib import Path
import json
class TeamPolicy(Base):
    def __init__(self):
        super().__init__()
        params=json.loads(Path(__file__).with_name('filter_model.json').read_text())['parameters']
        self.tracker=Filter(self.weights[:],params);self.weights=[*self.weights,1.]
