"""GLM r001 single-pause probe, using only ally health and public contact data."""
from solo_skill import SoloSkill, opportunity


class GlmDuel(SoloSkill):
    def __init__(self, selection=None):
        super().__init__(selection)
        self.paused = None

    def act(self, payload, base_actions):
        state = payload['state']
        context = opportunity(state)
        if context is None:
            self.paused = None
            return super().act(payload, base_actions)
        actor, unit, target, enemy = context
        pair = f"{unit['unit_type_id']}-{enemy['unit_type_id']}"
        mode = self.selection.get(pair, self.selection.get('*','baseline'))
        if mode == 'edge':
            original = self.selection
            self.selection = {'*': 'baseline'}
            try:
                result = super().act(payload, base_actions)
            finally:
                self.selection = original
            self.observation['mode'] = mode
            relation = state['relations'][actor][target]
            if relation['in_weapon_range'] is True and not relation['smac_attack_available']:
                result[int(actor[1:])] = 1
                self.observation['new'] = 1
            return result
        if mode != 'glm':
            return super().act(payload, base_actions)
        # Use the already-tested approach/fire branch until the GLM pause guard is satisfied.
        original = self.selection
        self.selection = {'*':'press'}
        try:
            result = super().act(payload,base_actions)
        finally:
            self.selection = original
        entry = self.observation
        entry['mode'] = 'glm'
        if entry['cd'] <= state['step_mul']:
            self.paused = None
        frac = unit['effective_health']/(unit['max_health']+unit['max_shield'])
        if frac <= .35 and entry['cd'] > state['step_mul'] and self.paused != (actor,target):
            result[int(actor[1:])] = 1
            entry['new'] = 1
            self.paused = (actor,target)
        return result
