"""Same tested schema-3 architecture; only public feature dimensions differ."""
from dataclasses import dataclass
from rl_v3.model import Config as BaseConfig, ActorCritic as BaseModel, export_numpy


@dataclass(frozen=True)
class Config(BaseConfig):
    race: str = 'zerg'


class ActorCritic(BaseModel):
    def __init__(self, config=Config()):
        if config.race != 'zerg':
            raise ValueError('Zerg model requires Zerg features')
        super().__init__(config)
