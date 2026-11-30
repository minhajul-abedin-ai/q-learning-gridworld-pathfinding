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
    """Each CSV exporter must create its destination without running main()."""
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

    (output_dir / "environment_layout.csv").unlink()
    output_dir.rmdir()
    agent = SimpleNamespace(q_table=np.zeros((5, 5, 4)))
    train.export_q_values(agent)
    values = pd.read_csv(output_dir / "final_q_values.csv")
    assert len(values) == 25
    assert {"Q_N", "Q_S", "Q_E", "Q_W", "state_value"}.issubset(values.columns)


def test_exported_csv_preserves_cell_types_and_q_value_coordinates(tmp_path, monkeypatch):
    """Exports must preserve grid labels, action ordering and 1-based coordinates."""
    from types import SimpleNamespace

    import numpy as np
    import pandas as pd
    import train

    output_dir = tmp_path / "exports"
    monkeypatch.setattr(train, "DATA", output_dir)

    train.export_environment_layout()
    layout = pd.read_csv(output_dir / "environment_layout.csv")
    assert list(layout.columns) == ["row", "column", "cell_type"]
    assert len(layout) == 25
    assert len(layout[["row", "column"]].drop_duplicates()) == 25
    cells = layout.set_index(["row", "column"])["cell_type"]
    assert cells.loc[(2, 1)] == "START"
    assert cells.loc[(5, 5)] == "GOAL"
    assert cells.loc[(2, 4)] == "JUMP_IN"
    assert cells.loc[(4, 4)] == "JUMP_OUT"
    for state in ((3, 3), (3, 4), (3, 5), (4, 3)):
        assert cells.loc[state] == "OBSTACLE"
    assert cells.loc[(1, 1)] == "FREE"

    q_table = np.arange(5 * 5 * 4, dtype=float).reshape(5, 5, 4)
    train.export_q_values(SimpleNamespace(q_table=q_table))
    exported = pd.read_csv(output_dir / "final_q_values.csv")
    assert list(exported.columns) == [
        "row", "column", "Q_N", "Q_S", "Q_E", "Q_W", "state_value"
    ]
    assert len(exported) == 25
    assert len(exported[["row", "column"]].drop_duplicates()) == 25
    assert set(zip(exported["row"], exported["column"])) == {
        (row, col) for row in range(1, 6) for col in range(1, 6)
    }
    for record in exported.itertuples(index=False):
        expected = q_table[record.row - 1, record.column - 1]
        np.testing.assert_array_equal(
            [record.Q_N, record.Q_S, record.Q_E, record.Q_W],
            expected,
        )
        assert record.state_value == expected.max()


def test_q_learning_rejects_non_integer_state_coordinates():
    import numpy as np
    import pytest
    from src.q_learning_agent import QLearningAgent

    agent = QLearningAgent(epsilon=0)
    for state in ((1.5, 2), (1, 2.5), (True, 2), (1, False)):
        with pytest.raises(ValueError, match="coordinates must be integers"):
            agent.select_action(state)
        with pytest.raises(ValueError, match="coordinates must be integers"):
            agent.update(state, 0, -1, (2, 2), False)
        with pytest.raises(ValueError, match="coordinates must be integers"):
            agent.update((1, 1), 0, -1, state, False)

    # NumPy integer scalars are valid grid coordinates.
    assert agent._index((np.int64(1), np.int64(5))) == (0, 4)


def test_q_learning_rejects_boolean_action_indices_without_mutation():
    import numpy as np
    import pytest
    from src.q_learning_agent import QLearningAgent

    agent = QLearningAgent()
    original = agent.q_table.copy()
    for action_index in (True, False, np.bool_(True), np.bool_(False)):
        with pytest.raises(ValueError, match="action_index must be an integer"):
            agent.update((1, 1), action_index, 5, (1, 2), False)
        np.testing.assert_array_equal(agent.q_table, original)

    # NumPy integer action indices remain supported.
    agent.update((1, 1), np.int64(2), 5, (1, 2), False)
    assert agent.q_table[0, 0, 2] == pytest.approx(1.0)
