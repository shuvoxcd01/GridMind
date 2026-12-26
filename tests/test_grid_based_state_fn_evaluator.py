"""GridBasedStateFnEvaluator labels each value table it writes."""

import gymnasium as gym
import numpy as np
import pytest

from gridmind.utils.performance_evaluation.grid_based_state_fn_evaluator import (
    GridBasedStateFnEvaluator,
)
from gridmind.utils.vis_util import print_value_table

EPISODE_LENGTH = 2


class TwoStepGrid(gym.Env):
    """Observation (0, t); reward -1 per step; ends after two steps."""

    observation_space = gym.spaces.Box(0, EPISODE_LENGTH, shape=(2,), dtype=np.int64)
    action_space = gym.spaces.Discrete(1)

    def reset(self, seed=None, options=None):
        self.t = 0
        return np.array([0, self.t]), {}

    def step(self, action):
        self.t += 1
        return np.array([0, self.t]), -1.0, self.t == EPISODE_LENGTH, False, {}


class OnlyAction:
    def get_action(self, state):
        return 0

    def get_action_prob(self, state, action):
        return 1.0


def _evaluator(filename, num_episodes=3):
    return GridBasedStateFnEvaluator(
        env=TwoStepGrid(),
        policy_retriever_fn=OnlyAction,
        num_episodes=num_episodes,
        state_value_fn_retriever=lambda: (lambda s: float(s[1])),
        filename=str(filename),
    )


def test_tables_are_numbered(tmp_path):
    path = tmp_path / "values.txt"
    evaluator = _evaluator(path)
    evaluator.evaluate_performance()
    evaluator.evaluate_performance()
    text = path.read_text()
    assert "Evaluation 1 |" in text
    assert "Evaluation 2 |" in text
    assert text.index("Evaluation 1 |") < text.index("Evaluation 2 |")


def test_header_reports_training_progress(tmp_path):
    path = tmp_path / "values.txt"
    _evaluator(path).evaluate_performance(num_trained=300)
    assert "trained: 300" in path.read_text()


def test_header_reports_evaluation_episodes(tmp_path):
    path = tmp_path / "values.txt"
    _evaluator(path, num_episodes=3).evaluate_performance()
    text = path.read_text()
    assert "eval episodes: 3" in text
    assert "mean return: -2.00" in text
    assert "mean length: 2.0" in text


def test_without_training_progress_header_omits_it(tmp_path):
    # Divergence detectors call the evaluator with no arguments.
    path = tmp_path / "values.txt"
    _evaluator(path).evaluate_performance()
    text = path.read_text()
    assert "Evaluation 1 |" in text
    assert "trained:" not in text


def test_header_comes_before_its_table(tmp_path):
    path = tmp_path / "values.txt"
    _evaluator(path).evaluate_performance(num_trained=10)
    lines = path.read_text().splitlines()
    assert lines[0].startswith("Evaluation 1 |")
    assert lines[1].startswith("+")


def test_print_value_table_title(capsys, tmp_path):
    print_value_table([0, 1], [0, 0], [1.0, 2.0], title="My title")
    assert capsys.readouterr().out.splitlines()[0] == "My title"

    path = tmp_path / "table.txt"
    print_value_table([0, 1], [0, 0], [1.0, 2.0], title="My title", filename=path)
    assert path.read_text().splitlines()[0] == "My title"


def test_print_value_table_without_title_starts_with_table(capsys):
    print_value_table([0, 1], [0, 0], [1.0, 2.0])
    assert capsys.readouterr().out.startswith("+")


def _evaluator_with(tmp_path, **retrievers):
    return GridBasedStateFnEvaluator(
        env=TwoStepGrid(),
        policy_retriever_fn=OnlyAction,
        num_episodes=1,
        actions=[0],
        filename=str(tmp_path / "values.txt"),
        **retrievers,
    )


def test_neither_value_fn_is_a_clear_error(tmp_path):
    evaluator = _evaluator_with(tmp_path)
    with pytest.raises(AssertionError, match="must be set"):
        evaluator.evaluate_performance()


def test_both_value_fns_uses_the_state_value_fn(tmp_path):
    evaluator = _evaluator_with(
        tmp_path,
        state_value_fn_retriever=lambda: (lambda s: 7.5),
        action_value_fn_retriever=lambda: (lambda s, a: -1.5),
    )
    evaluator.evaluate_performance()
    text = (tmp_path / "values.txt").read_text()
    assert "7.5" in text
    assert "-1.5" not in text
