"""Tabular off-policy Q-learning agent."""

from __future__ import annotations

import numpy as np

from .grid_environment import State


class QLearningAgent:
    """Classic tabular Q-learning agent using an epsilon-greedy policy."""

    def __init__(
        self,
        alpha: float = 0.2,
        gamma: float = 0.9,
        epsilon: float = 0.1,
        seed: int = 42,
    ) -> None:
        for name, value in (("alpha", alpha), ("gamma", gamma), ("epsilon", epsilon)):
            if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
                raise ValueError(f"{name} must be a finite number")
            if not np.isfinite(value):
                raise ValueError(f"{name} must be a finite number")

        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be between 0 and 1")
        if not 0.0 <= gamma <= 1.0:
            raise ValueError("gamma must be between 0 and 1")
        if not 0.0 <= epsilon <= 1.0:
            raise ValueError("epsilon must be between 0 and 1")

        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.epsilon = float(epsilon)
        self.rng = np.random.default_rng(seed)
        self.q_table = np.zeros((5, 5, 4), dtype=float)

    @staticmethod
    def _index(state: State):
        """Convert a 1-indexed grid coordinate to a checked Q-table index."""
        if (
            not isinstance(state, tuple)
            or len(state) != 2
            or any(isinstance(value, bool) or not isinstance(value, (int, np.integer)) for value in state)
        ):
            raise ValueError("state must be a pair of integer grid coordinates")

        row, col = state
        if not (1 <= row <= 5 and 1 <= col <= 5):
            raise ValueError(f"state {state!r} is outside the 5x5 Q-table")

        return int(row) - 1, int(col) - 1

    @staticmethod
    def _validate_action_index(action_index: int) -> None:
        if (
            isinstance(action_index, bool)
            or not isinstance(action_index, (int, np.integer))
            or not 0 <= action_index < 4
        ):
            raise ValueError("action_index must be an integer from 0 to 3")

    def select_action(self, state: State) -> int:
        """Choose an action index with epsilon-greedy exploration."""
        row, col = self._index(state)
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, 4))

        return int(np.argmax(self.q_table[row, col]))

    def update(
        self,
        state: State,
        action_index: int,
        reward: float,
        next_state: State,
        done: bool,
    ) -> None:
        """Apply the standard Q-learning Temporal Difference update."""
        row, col = self._index(state)
        next_row, next_col = self._index(next_state)
        self._validate_action_index(action_index)
        if not isinstance(done, (bool, np.bool_)):
            raise ValueError("done must be a boolean")
        if isinstance(reward, (bool, np.bool_)) or not isinstance(reward, (int, float, np.integer, np.floating)):
            raise ValueError("reward must be a finite number")
        try:
            reward_value = float(reward)
        except OverflowError as exc:
            raise ValueError("reward must be a finite number") from exc
        if not np.isfinite(reward_value):
            raise ValueError("reward must be a finite number")

        current = self.q_table[row, col, action_index]
        with np.errstate(over="ignore", invalid="ignore"):
            if done:
                target = reward_value
            else:
                target = reward_value + self.gamma * np.max(self.q_table[next_row, next_col])

            if not np.isfinite(target):
                raise ValueError("TD target must be finite")

            updated_value = current + self.alpha * (target - current)
            if not np.isfinite(updated_value):
                raise ValueError("updated Q-value must be finite")

        # Commit only after the full TD calculation has been validated.
        self.q_table[row, col, action_index] = updated_value

    def state_values(self) -> np.ndarray:
        """Return V(s)=max_a Q(s,a) for every grid cell."""
        return np.max(self.q_table, axis=2)

    def greedy_policy(self) -> np.ndarray:
        """Return the greedy action index for each state."""
        return np.argmax(self.q_table, axis=2)
