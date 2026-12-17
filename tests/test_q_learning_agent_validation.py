import numpy as np
import pytest

from q_learning_gridworld.q_learning_agent import QLearningAgent


@pytest.mark.parametrize("parameter", ["alpha", "gamma", "epsilon"])
@pytest.mark.parametrize("value", [True, False, "0.5", None, [], object()])
def test_hyperparameters_reject_non_numeric_values(parameter, value):
    with pytest.raises(ValueError, match=parameter):
        QLearningAgent(**{parameter: value})


@pytest.mark.parametrize("parameter", ["alpha", "gamma", "epsilon"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf"), -0.1, 1.1, 10**1000])
def test_hyperparameters_reject_non_finite_or_out_of_range_values(parameter, value):
    with pytest.raises(ValueError, match=parameter):
        QLearningAgent(**{parameter: value})


@pytest.mark.parametrize("parameter", ["alpha", "gamma", "epsilon"])
@pytest.mark.parametrize("value", [0, 0.0, 0.5, 1, 1.0, np.float64(0.25)])
def test_hyperparameters_accept_real_values_inclusive_range(parameter, value):
    agent = QLearningAgent(**{parameter: value})
    assert getattr(agent, parameter) == float(value)
