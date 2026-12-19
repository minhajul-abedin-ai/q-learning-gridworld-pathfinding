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


@pytest.mark.parametrize("parameter", ["alpha", "gamma", "epsilon"])
@pytest.mark.parametrize("invalid_value", [float("nan"), float("inf"), float("-inf"), True, "0.5"])
def test_constructor_rejects_non_finite_or_non_numeric_hyperparameters(parameter, invalid_value):
    with pytest.raises(ValueError, match=f"{parameter} must be a finite number"):
        QLearningAgent(**{parameter: invalid_value})


@pytest.mark.parametrize(
    ("parameter", "invalid_value"),
    [("alpha", -0.01), ("alpha", 1.01), ("gamma", -0.01), ("gamma", 1.01),
     ("epsilon", -0.01), ("epsilon", 1.01)],
)
def test_constructor_rejects_hyperparameters_outside_unit_interval(parameter, invalid_value):
    with pytest.raises(ValueError, match=f"{parameter} must be between 0 and 1"):
        QLearningAgent(**{parameter: invalid_value})


def test_constructor_accepts_numpy_finite_scalar_hyperparameters():
    agent = QLearningAgent(alpha=np.float64(0.2), gamma=np.float64(0.9), epsilon=np.float64(0.1))
    assert (agent.alpha, agent.gamma, agent.epsilon) == (0.2, 0.9, 0.1)


@pytest.mark.parametrize(
    "reward",
    [float("nan"), float("inf"), float("-inf"), True, "1.0", 10**1000, -(10**1000)],
)
def test_update_rejects_invalid_reward_without_mutating_table(reward):
    agent = QLearningAgent()
    before = agent.q_table.copy()

    with pytest.raises(ValueError, match="reward must be a finite number"):
        agent.update((2, 1), 0, reward, (2, 2), False)

    np.testing.assert_array_equal(agent.q_table, before)


def test_update_accepts_finite_numpy_reward():
    agent = QLearningAgent(alpha=1.0)
    agent.update((2, 1), 0, np.float64(2.5), (2, 2), True)

    assert agent.q_table[1, 0, 0] == 2.5


@pytest.mark.parametrize(
    ("current_value", "next_value", "reward"),
    [
        (0.0, 1e308, 1e308),
        (-1e308, 0.0, 1e308),
    ],
)
def test_update_rejects_overflowing_td_calculation_without_mutating_table(
    current_value, next_value, reward
):
    agent = QLearningAgent(alpha=1.0, gamma=1.0)
    agent.q_table[1, 0, 0] = current_value
    agent.q_table[1, 1, 0] = next_value
    before = agent.q_table.copy()

    with pytest.raises(ValueError, match="(TD target|updated Q-value) must be finite"):
        agent.update((2, 1), 0, reward, (2, 2), False)

    np.testing.assert_array_equal(agent.q_table, before)


@pytest.mark.parametrize("done", [0, 1, "False", None, object()])
def test_update_rejects_non_boolean_terminal_flag_without_mutating_table(done):
    agent = QLearningAgent()
    before = agent.q_table.copy()

    with pytest.raises(ValueError, match="done must be a boolean"):
        agent.update((2, 1), 0, 1.0, (2, 2), done)

    np.testing.assert_array_equal(agent.q_table, before)


def test_update_accepts_numpy_boolean_terminal_flag():
    agent = QLearningAgent(alpha=1.0)
    agent.update((2, 1), 0, 2.5, (2, 2), np.bool_(True))

    assert agent.q_table[1, 0, 0] == 2.5



def test_update_accepts_numpy_false_terminal_flag_and_bootstraps():
    agent = QLearningAgent(alpha=1.0, gamma=0.9)
    agent.q_table[1, 1, :] = [4.0, 2.0, 1.0, 0.0]

    agent.update((2, 1), 0, 1.0, (2, 2), np.bool_(False))

    assert agent.q_table[1, 0, 0] == pytest.approx(4.6)
