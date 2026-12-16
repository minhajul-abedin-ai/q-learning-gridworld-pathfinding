import numpy as np
import pytest

from src.q_learning_agent import QLearningAgent


@pytest.mark.parametrize("state", [(0, 1), (6, 1), (1, -1), (1, 6)])
def test_select_action_rejects_coordinates_outside_q_table(state):
    agent = QLearningAgent()
    with pytest.raises(ValueError, match="outside the 5x5 Q-table"):
        agent.select_action(state)


@pytest.mark.parametrize("state", [(1,), (1, 2, 3), (True, 2), ("1", 2), [1, 2]])
def test_select_action_rejects_malformed_state(state):
    agent = QLearningAgent()
    with pytest.raises(ValueError, match="pair of integer grid coordinates"):
        agent.select_action(state)


@pytest.mark.parametrize("action_index", [-1, 4, True, 1.5])
def test_update_rejects_invalid_action_indices_without_mutating_table(action_index):
    agent = QLearningAgent()
    before = agent.q_table.copy()

    with pytest.raises(ValueError, match="action_index must be an integer from 0 to 3"):
        agent.update((2, 1), action_index, 1.0, (2, 2), False)

    np.testing.assert_array_equal(agent.q_table, before)


def test_update_rejects_invalid_next_state_without_mutating_table():
    agent = QLearningAgent()
    before = agent.q_table.copy()

    with pytest.raises(ValueError, match="outside the 5x5 Q-table"):
        agent.update((2, 1), 0, 1.0, (0, 2), False)

    np.testing.assert_array_equal(agent.q_table, before)


def test_valid_numpy_integer_action_index_updates_q_value():
    agent = QLearningAgent(alpha=1.0, gamma=0.9)
    agent.update((2, 1), np.int64(0), 2.0, (2, 2), True)

    assert agent.q_table[1, 0, 0] == 2.0
