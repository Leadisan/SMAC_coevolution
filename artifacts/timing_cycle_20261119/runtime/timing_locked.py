"""Sensitivity arm preferring the pending original eligible pair on the next frame."""
from timing_runtime import TimingMatch, visible_features


class TimingLockedMatch(TimingMatch):
    """Starts the original pair even when the ordinary actor/target ranking changes.

    The official policy independently ranks the next observation. This diagnostic
    substitutes a tie-breaking/priority rule on the very next observation only,
    and only while the original native owner, target, and admission are still legal.
    """

    def step(self, deterministic=True):
        if self.pending is None:
            return super().step(deterministic)

        before = self.peek_timing()
        natural = before['pair']
        check = self._recheck(natural)
        if check['status'] != 'new_pair_started' or not check['original_still_eligible']:
            return super().step(deterministic)

        # Seed exactly the state established by the original bind/start path.
        # Each archived policy layer then uses this active pair; the parent rule
        # still steps exactly once and the native simulator receives five actions.
        original_payload = self.payload
        owner, target = check['pair']
        assert self.option is None and self.pending is not None
        self.option = [owner, target, 0]
        self.invocations += 1
        self.policy.reset()
        self.accepted_move = False
        row, token = super().step(deterministic)
        assert [row['owner'],row['target']] == [owner,target] and row['elapsed'] == 0
        assert row['invocation'] == self.invocations and not row['timing_deferred']
        assert row['masks'][owner][6+target]
        check.update(natural_status=check['status'], natural_pair=natural,
                     new_pair=[owner,target], status='same_pair_started',
                     intervention='prefer_original_eligible_pair')
        row.update(started=True, eligible=[owner,target], timing_opportunity=True,
                   timing_choice_eligible=False, timing_offer=[owner,target],
                   timing_recheck=check, timing_natural_offer=natural)
        # These timing features describe the actual re-evaluated pair. Natural
        # offer/features remain available for checking the displaced priority.
        row['timing_features'] = visible_features(original_payload, [owner,target])
        row['timing_natural_features'] = before['features']
        if token is not None:
            token['new_segment'] = True
        return row, token
