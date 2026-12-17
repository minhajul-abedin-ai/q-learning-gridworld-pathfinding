import math

import numpy as np
import pytest

from src.q_learning_agent import QLearningAgent


@pytest.mark.parametrize("parameter", ["alpha", "gamma", "epsilon"])
@pytest.mark.parametrize("invalid", [math.nan, math.inf, -math.inf, True, False, "0.5", None])
def test_rejects_invalid_hyperparameters(parameter, invalid):
    with pytest.raises(ValueError, match=parameter):
        QLearningAgent(**{parameter: invalid})


@pytest.mark.parametrize("parameter", ["alpha", "gamma", "epsilon"])
def test_rejects_integer_that_overflows_float_conversion(parameter):
    with pytest.raises(ValueError, match=parameter):
        QLearningAgent(**{parameter: 10**10000})


@pytest.mark.parametrize("parameter", ["alpha", "gamma", "epsilon"])
@pytest.mark.parametrize("valid", [0, 0.0, 0.5, 1, 1.0])
def test_accepts_finite_numeric_boundaries_and_values(parameter, valid):
    agent = QLearningAgent(**{parameter: valid})
    assert getattr(agent, parameter) == float(valid)


def test_accepts_numpy_real_scalars():
    agent = QLearningAgent(alpha=np.float32(0.25), gamma=np.float64(0.75))
    assert agent.alpha == pytest.approx(0.25)
    assert agent.gamma == pytest.approx(0.75)
