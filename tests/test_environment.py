from src.grid_environment import GridWorld


def test_start_state():
    env = GridWorld()
    assert env.reset() == (2, 1)


def test_wall_collision_keeps_state():
    env = GridWorld()
    env.state = (1, 1)
    transition = env.step("N")
    assert transition.next_state == (1, 1)
    assert transition.reward == -1
    assert transition.done is False


def test_jump_transition():
    env = GridWorld()
    env.state = (2, 3)
    transition = env.step("E")
    assert transition.next_state == (4, 4)
    assert transition.reward == 5


def test_goal_transition():
    env = GridWorld()
    env.state = (5, 4)
    transition = env.step("E")
    assert transition.next_state == (5, 5)
    assert transition.reward == 10
    assert transition.done is True


def test_goal_is_absorbing_and_does_not_repeat_terminal_reward():
    env = GridWorld()
    env.state = (5, 4)
    first = env.step("E")
    assert first.next_state == (5, 5)
    assert first.reward == 10
    assert first.done is True

    for action in GridWorld.ACTIONS:
        later = env.step(action)
        assert later.next_state == (5, 5)
        assert later.reward == 0
        assert later.done is True
        assert env.state == (5, 5)


def test_reset_reopens_episode_after_terminal_goal():
    env = GridWorld()
    env.state = (5, 4)
    assert env.step("E").done is True
    assert env.reset() == (2, 1)
    next_move = env.step("E")
    assert next_move.next_state == (2, 2)
    assert next_move.reward == -1
    assert next_move.done is False


def test_importing_train_does_not_create_output_directories(monkeypatch):
    """Importing training helpers must not create files or directories."""
    import importlib
    from pathlib import Path

    created = []
    original_mkdir = Path.mkdir

    def track_mkdir(path, *args, **kwargs):
        if path.name in {"data", "results"}:
            created.append(path)
        return original_mkdir(path, *args, **kwargs)

    monkeypatch.setattr(Path, "mkdir", track_mkdir)
    import train

    importlib.reload(train)
    assert created == []


def test_standalone_export_helpers_create_missing_data_directory(tmp_path, monkeypatch):
    """Exports should work without first running the full training pipeline."""
    from types import SimpleNamespace

    import numpy as np
    import pandas as pd
    import train

    output_dir = tmp_path / "nested" / "data"
    monkeypatch.setattr(train, "DATA", output_dir)
    assert not output_dir.exists()

    train.export_environment_layout()
    layout = pd.read_csv(output_dir / "environment_layout.csv")
    assert len(layout) == 25

    # Remove the directory again to test the Q-value helper independently.
    (output_dir / "environment_layout.csv").unlink()
    output_dir.rmdir()
    agent = SimpleNamespace(q_table=np.zeros((5, 5, 4)))
    train.export_q_values(agent)
    values = pd.read_csv(output_dir / "final_q_values.csv")
    assert len(values) == 25
    assert set(["Q_N", "Q_S", "Q_E", "Q_W", "state_value"]).issubset(values.columns)
