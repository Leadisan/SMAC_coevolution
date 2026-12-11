"""Run front-line protection, spatial separation on cooldown and Colossus shot choice."""
import importlib.util
from pathlib import Path


def module(stem):
    source = Path(__file__).with_name(stem + '.py')
    spec = importlib.util.spec_from_file_location('battle_team_' + stem, source)
    imported = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(imported)
    return imported


protected = module('guarded_spacing')
targeting = module('beam_targets')


class TeamPolicy:
    def __init__(self, variant):
        if variant != 'battle_team':
            raise ValueError(variant)
        self.controller = protected.TeamPolicy('guarded_spacing')
        self.telemetry = {}

    def act(self, payload, base_actions):
        orders = self.controller.act(payload, base_actions)
        self.telemetry = {**self.controller.telemetry, 'retargets': []}
        if self.telemetry['guard']:
            # The rescue was allowed because teammates were already covering
            # this actor. Preserve the complete set of supporting orders.
            return orders
        self.telemetry['retargets'] = targeting.choose_targets(payload['state'], orders)
        return orders
