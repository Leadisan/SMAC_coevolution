"""Public Zerg entities, explicit executed history and Baneling danger edges."""
from rl_v3.features import FeatureBuilder as BaseFeatureBuilder


class FeatureBuilder(BaseFeatureBuilder):
    def __init__(self):
        super().__init__(race='zerg')
