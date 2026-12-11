"""Public-observation adapter contract. Bindings never silently change mid-option."""
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np


@dataclass
class ContractHistory:
    previous_state: dict | None = None
    previous_base_action: np.ndarray | None = None
    previous_exec_action: np.ndarray | None = None
    base_action: np.ndarray | None = None


@dataclass
class Binding:
    units: tuple[int, int]
    target_enemy: str | None = None
    protect_ally: str | None = None
    contract_id: str = 'custom'
    max_steps: int = 6
    min_steps: int = 0
    started_at: int | None = None
    memory: dict = field(default_factory=dict)
    allow_termination: bool = True

    def __post_init__(self):
        self.units = tuple(int(i) for i in self.units)
        if len(self.units) != 2 or len(set(self.units)) != 2 or any(i not in range(5) for i in self.units):
            raise ValueError('Binding requires two distinct allied slots')
        if self.target_enemy is not None and self.target_enemy not in [f'e{i}' for i in range(5)]:
            raise ValueError('Invalid bound enemy ID')
        if self.protect_ally is not None and self.protect_ally not in [f'u{i}' for i in range(5)]:
            raise ValueError('Invalid protected ally ID')
        if not 0 <= self.min_steps <= self.max_steps or not 2 <= self.max_steps <= 6:
            raise ValueError('Contract max_steps must be 2..6; min_steps 0..max_steps')


@dataclass(frozen=True)
class ExitDecision:
    kind: str
    reason: str

    def __post_init__(self):
        if self.kind not in ('hard', 'soft') or not self.reason:
            raise ValueError('ExitDecision needs a hard/soft kind and nonempty reason')


class ContractAdapter(Protocol):
    def try_bind(self, step: int, state: dict, history: ContractHistory) -> Binding | None: ...
    def action_mask(self, step: int, state: dict, binding: Binding, legal: np.ndarray) -> np.ndarray: ...
    def check_exit(self, step: int, state: dict, binding: Binding) -> ExitDecision | None: ...


def binding_features(binding):
    roles = np.zeros(5, np.int64)
    enemies = np.zeros(5, np.int64)
    protected = np.zeros(5, bool)
    if binding is not None:
        roles[list(binding.units)] = [1, 2]
        if binding.target_enemy is not None:
            enemies[int(binding.target_enemy[1:])] = 1
        if binding.protect_ally is not None:
            i = int(binding.protect_ally[1:])
            protected[i] = True
            if roles[i] == 0:
                roles[i] = 3
    return roles, enemies, protected


def binding_record(binding):
    if binding is None:
        return dict(units=[-1, -1], target_enemy=-1, protect_ally=-1, contract_id='')
    return dict(units=list(binding.units),
                target_enemy=-1 if binding.target_enemy is None else int(binding.target_enemy[1:]),
                protect_ally=-1 if binding.protect_ally is None else int(binding.protect_ally[1:]),
                contract_id=binding.contract_id)
