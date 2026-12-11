"""Deploy at most the first matching deferral in each SC2 game."""
from timing_runtime import TimingMatch, matches_timing


class TimingOnceMatch(TimingMatch):
    def __init__(self, *args, **kwargs):
        if kwargs.get('force_at') is not None:
            raise ValueError('Deployment starts from pre-action observations; force_at is reserved for replay diagnostics.')
        super().__init__(*args, **kwargs)
        self.once_used = 0
        self.once_first_step = None
        self.once_condition = self._gate

    def step(self, deterministic=True):
        used = self.once_used
        row, token = super().step(deterministic)
        available = bool(row['timing_choice_eligible'])
        matching = available and matches_timing(row['timing_features'], self.once_condition)
        deferred = bool(row['timing_deferred'])
        assert deferred == (matching and used == 0)
        if deferred:
            self.once_used = 1
            self.once_first_step = row['step']
            # Clearing only the timing predicate preserves the queued next-frame
            # re-evaluation and the original controller's full continuation.
            self._gate = ()
        row.update(timing_once_used_before=used, timing_once_used_after=self.once_used,
                   timing_once_matching=bool(matching), timing_once_allowed=available and used==0,
                   timing_once_suppressed_after_cap=bool(matching and used))
        return row, token

    def finish(self, replay_path):
        episode = super().finish(replay_path)
        episode.update(timing_once_deferrals=self.once_used, timing_once_first_step=self.once_first_step)
        return episode
