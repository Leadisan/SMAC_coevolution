from join_line import TeamPolicy as Champion

branch = {}


class TeamPolicy:
    def __init__(self):
        self.policy = Champion()
        self.step = 0

    def act(self, state, commands):
        proposed, mode = self.policy.act(state, commands)
        self.step += 1
        if self.step == branch['step']:
            actor = branch['actor']
            assert proposed == branch['original_actions']
            action = branch['action']
            if action != proposed[actor]:
                proposed = proposed.copy()
                proposed[actor] = action
                mode = f'one_step_u{actor}_a{action}'
        return proposed, mode
