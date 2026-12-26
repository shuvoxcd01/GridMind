"""GridBasedStateFnEvaluator needs at least one value function."""

import gymnasium as gym
import numpy as np
import pytest

from gridmind.utils.performance_evaluation.grid_based_state_fn_evaluator import (
    GridBasedStateFnEvaluator,
)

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
