"""Replace the proposed joint command before committing it to the controller and SC2."""
from timing_runtime import Match, bind, old, public_positions


class TeamMatch(Match):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.accepted_move=False
        self.previous_public=None
        self.commit_incumbent=self.manager.commit_final_actions
        self.manager.commit_final_actions=self.commit_team_orders

    def commit_team_orders(self,actions):
        self.p0=actions.copy()
        # Episode IDs and seeds are not input features. Both controller memories
        # are updated from submitted orders, including after a candidate override.
        state=self.payload['state'].copy()
        state.pop('episode',None)
        view={'state':state,'questions':self.payload['questions']}
        replacement=self.team.act(view,actions.copy())
        assert len(replacement)==5 and all(type(a) is int for a in replacement)
        for i,a in enumerate(replacement):
            assert 0<=a<11 and self.env.get_avail_agent_actions(i)[a],(i,a)
        actions[:]=replacement
        self.commit_incumbent(actions)

    def step(self,deterministic=True):
        assert deterministic
        before=self.payload
        pair=self.option[:2] if self.option is not None else bind(before,self.plan)
        if self.option is None:self.accepted_move=False
        if pair is not None:
            owner,target=pair
            self.policy.public_input=(before,owner,target,self.previous_public)
            self.policy.target=target
            self.policy.cd=before['state']['allies'][f'u{owner}']['weapon_cooldown_loops']
            self.policy.prior_accepted_move=self.accepted_move
            self.policy.inputs=(old.route_inputs(before,owner,target) if self.policy.cd>8 else
                                dict(standing=None,projected={},lower=[],margins={}))
        row,token=super().step(deterministic=True)
        assert row['actions']==self.previous
        if row['owner'] is not None:
            self.accepted_move|=(row['owner_cd']>8 and 2<=row['owner_action']<=5
                                 and row['native_submissions'][row['owner']]=='accepted')
        self.previous_public=public_positions(before)
        row['p0']=self.p0
        return row,token
