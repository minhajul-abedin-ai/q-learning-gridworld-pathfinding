import pytest

from src.q_learning_agent import QLearningAgent


@pytest.mark.parametrize("parameter", ["alpha", "gamma", "epsilon"])
@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), float("-inf"), 10**1000])
def test_hyperparameters_reject_non_finite_or_unrepresentable_values(parameter, invalid):
    with pytest.raises(ValueError, match=parameter):
        QLearningAgent(**{parameter: invalid})


@pytest.mark.parametrize("parameter", ["alpha", "gamma", "epsilon"])
@pytest.mark.parametrize("valid", [0, 0.0, 0.5, 1, 1.0])
def test_hyperparameters_accept_finite_values_in_unit_interval(parameter, valid):
    agent = QLearningAgent(**{parameter: valid})
    assert getattr(agent, parameter) == float(valid)


@pytest.mark.parametrize("parameter", ["alpha", "gamma", "epsilon"])
@pytest.mark.parametrize("invalid", [-0.01, 1.01, "0.5", None, True])
def test_hyperparameters_reject_out_of_range_or_non_numeric_values(parameter, invalid):
    with pytest.raises(ValueError, match=parameter):
        QLearningAgent(**{parameter: invalid})
