"""Deterministic regression tests for the tabular Q-learning update."""

import numpy as np
import pytest

from src.q_learning_agent import QLearningAgent


def test_nonterminal_update_uses_bellman_optimality_target():
    agent = QLearningAgent(alpha=0.5, gamma=0.9, epsilon=0.0, seed=7)
    state = (1, 1)
    next_state = (1, 2)
    agent.q_table[0, 0, 2] = 2.0
    agent.q_table[0, 1] = [1.0, 2.0, 3.0, 4.0]

    agent.update(state, action_index=2, reward=5.0,
                 next_state=next_state, done=False)

    # target = 5 + 0.9 * max([1, 2, 3, 4]) = 8.6
    # Q <- 2 + 0.5 * (8.6 - 2) = 5.3
    assert agent.q_table[0, 0, 2] == pytest.approx(5.3)


def test_terminal_update_does_not_bootstrap_from_next_state():
    agent = QLearningAgent(alpha=0.25, gamma=0.9, epsilon=0.0, seed=7)
    agent.q_table[4, 4] = [100.0, 200.0, 300.0, 400.0]
    agent.q_table[4, 3, 2] = 2.0

    agent.update((5, 4), action_index=2, reward=10.0,
                 next_state=(5, 5), done=True)

    # Terminal target is reward only: 2 + 0.25 * (10 - 2) = 4.
    assert agent.q_table[4, 3, 2] == pytest.approx(4.0)


def test_learning_rate_one_replaces_value_with_full_target():
    agent = QLearningAgent(alpha=1.0, gamma=0.5, epsilon=0.0, seed=7)
    agent.q_table[0, 1] = [0.0, 1.0, 2.0, 3.0]

    agent.update((1, 1), action_index=0, reward=-1.0,
                 next_state=(1, 2), done=False)

    assert agent.q_table[0, 0, 0] == pytest.approx(0.5)


def test_state_values_and_greedy_policy_match_q_table():
    agent = QLearningAgent(seed=7)
    agent.q_table[1, 2] = [0.0, 4.0, 2.0, 1.0]

    values = agent.state_values()
    policy = agent.greedy_policy()

    assert values.shape == (5, 5)
    assert policy.shape == (5, 5)
    assert values[1, 2] == pytest.approx(4.0)
    assert policy[1, 2] == 1


@pytest.mark.parametrize("kwargs", [
    {"alpha": -0.1},
    {"alpha": 1.1},
    {"gamma": -0.1},
    {"gamma": 1.1},
    {"epsilon": -0.1},
    {"epsilon": 1.1},
])
def test_agent_rejects_out_of_range_hyperparameters(kwargs):
    with pytest.raises(ValueError):
        QLearningAgent(**kwargs)
