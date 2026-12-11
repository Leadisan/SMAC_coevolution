"""Opt-in whole-game policy for protoss_5_vs_5; make a fresh instance each game."""
from pathlib import Path
import sys
GROUP=Path(__file__).resolve().parents[1]/'group'
sys.path.insert(0,str(GROUP))
from available_skills import existing_group_deployment, experimental_option

class TeamPolicy:
    def __init__(self,variant="four_unit"):
        if variant!="four_unit":raise ValueError(variant)
        self.original=existing_group_deployment()
        self.option=experimental_option(4,"frozen_tree")
        self.telemetry={}

    def act(self,payload,base_actions):
        original=self.original.act(payload,base_actions)
        actions=self.option.act(payload,original)
        self.telemetry=dict(self.original.telemetry,arm=self.option.arm,original=original,
                            used=len(self.option.events),exit=self.option.ended)
        return actions
