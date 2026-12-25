import pytest

from src.experiments import train_agent


def test_custom_moving_average_window_uses_matching_log_column():
    result = train_agent(
        seed=7,
        max_episodes=3,
        max_steps_per_episode=5,
        moving_average_window=2,
        early_stop_threshold=float("inf"),
    )

    assert "moving_average_2" in result.log.columns
    assert "moving_average_30" not in result.log.columns
    assert result.log["moving_average_2"].iloc[0] != result.log["moving_average_2"].iloc[0]
    assert result.final_moving_average == result.log["moving_average_2"].iloc[-1]


def test_moving_average_window_must_be_positive():
    with pytest.raises(ValueError, match="moving_average_window must be at least 1"):
        train_agent(moving_average_window=0)
