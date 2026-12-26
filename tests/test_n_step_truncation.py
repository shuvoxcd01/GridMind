"""n-step methods must bootstrap past a time-limit cutoff, but not past a real end.

The ``SnB`` versions follow the book and never bootstrap past the end, even
after a cutoff; their tests pin that behaviour down.

The chain env gives reward 1 per step and stops after ``length`` steps, either
terminated or truncated. The state where it stops is preset to 10, the value of
an endless stream of reward 1 at gamma 0.9 (1 / (1 - 0.9)). With step size 1,
one episode sets each visited state straight to its n-step return. "both" is
gymnasium's case of terminating on the last allowed step.
"""

import gymnasium as gym
import numpy as np
import pytest

from gridmind.algorithms import NStepSARSATabular
from gridmind.algorithms.tabular import (
    NStepSARSASnB,
    NStepTDPrediction,
    NStepTDPredictionSnB,
)
from gridmind.policies.random_policy import RandomPolicy

GAMMA = 0.9
TAIL_VALUE = 10.0


class ChainEnv(gym.Env):
    """The observation is the step count; every step gives reward 1."""

    def __init__(self, length: int, end: str):
        assert end in ("terminated", "truncated", "both")
        self.length = length
        self.end = end
        self.observation_space = gym.spaces.Discrete(length + 1)
        self.action_space = gym.spaces.Discrete(2)
        self.count = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.count = 0
        return self.count, {}

    def step(self, action):
        self.count += 1
        stop = self.count == self.length
        terminated = stop and self.end in ("terminated", "both")
        truncated = stop and self.end in ("truncated", "both")
        return self.count, 1.0, terminated, truncated, {}


# (length, end, n, expected values of states 0 .. length-1, then the book's)
CASES = [
    # Cut off before n steps fit: the tail value still counts.
    # V0 = 1 + 0.9 + 0.81 * 10 = 10, V1 = 1 + 0.9 * 10 = 10
    pytest.param(
        2, "truncated", 3, [10.0, 10.0], [1.9, 1.0], id="truncated-n-past-end"
    ),
    # A real end: nothing after it, so no bootstrap.
    pytest.param(
        2, "terminated", 3, [1.9, 1.0], [1.9, 1.0], id="terminated-n-past-end"
    ),
    # n fits once mid-episode (V0 bootstraps from V2, still 0 then),
    # then the cutoff tail for V1 and V2.
    pytest.param(
        3, "truncated", 2, [1.9, 10.0, 10.0], [1.9, 1.9, 1.0], id="truncated-n-fits"
    ),
    pytest.param(
        3, "terminated", 2, [1.9, 1.9, 1.0], [1.9, 1.9, 1.0], id="terminated-n-fits"
    ),
    # Ended on the last allowed step: gymnasium sets both flags. A real end
    # wins, so still no bootstrap.
    pytest.param(2, "both", 3, [1.9, 1.0], [1.9, 1.0], id="both-n-past-end"),
    pytest.param(3, "both", 2, [1.9, 1.9, 1.0], [1.9, 1.9, 1.0], id="both-n-fits"),
]


def _td_values(cls, length, end, n):
    algorithm = cls(
        env=ChainEnv(length=length, end=end),
        policy=RandomPolicy(num_actions=2),
        n=n,
        step_size=1.0,
        discount_factor=GAMMA,
    )
    algorithm.V[length] = TAIL_VALUE
    algorithm.train(num_episodes=1, prediction_only=True, save_policy=False)
    return [algorithm.V[s] for s in range(length)]


def _sarsa_values(cls, length, end, n):
    algorithm = cls(
        env=ChainEnv(length=length, end=end),
        n=n,
        step_size=1.0,
        discount_factor=GAMMA,
    )
    # Both actions lead the same way, so whichever one gets picked is updated.
    algorithm.q_values[length] = np.full(2, TAIL_VALUE)
    algorithm.train(num_episodes=1, prediction_only=False, save_policy=False)
    return [max(algorithm.q_values[s]) for s in range(length)]


@pytest.mark.parametrize("length, end, n, expected, book", CASES)
def test_n_step_td_prediction_bootstraps_only_on_truncation(
    length, end, n, expected, book
):
    values = _td_values(NStepTDPrediction, length, end, n)
    assert values == pytest.approx(expected)


@pytest.mark.parametrize("length, end, n, expected, book", CASES)
def test_n_step_sarsa_bootstraps_only_on_truncation(length, end, n, expected, book):
    values = _sarsa_values(NStepSARSATabular, length, end, n)
    assert values == pytest.approx(expected)


@pytest.mark.parametrize("length, end, n, expected, book", CASES)
def test_n_step_td_prediction_snb_never_bootstraps_past_the_end(
    length, end, n, expected, book
):
    values = _td_values(NStepTDPredictionSnB, length, end, n)
    assert values == pytest.approx(book)


@pytest.mark.parametrize("length, end, n, expected, book", CASES)
def test_n_step_sarsa_snb_never_bootstraps_past_the_end(length, end, n, expected, book):
    values = _sarsa_values(NStepSARSASnB, length, end, n)
    assert values == pytest.approx(book)
