"""Wrappers that scale by the observation bounds need finite bounds."""

import gymnasium as gym
import numpy as np
import pytest

from gridmind.wrappers.env_wrappers.grid_discretization_wrapper import (
    GridDiscretizationWrapper,
)
from gridmind.wrappers.env_wrappers.normalized_observation_wrapper import (
    NormalizedObservationWrapper,
)

# CartPole's velocity dimensions (1 and 3) have infinite bounds.
CARTPOLE_HIGH = np.array([4.8, 3.0, 0.42, 3.5])


def test_grid_wrapper_rejects_infinite_bounds():
    with pytest.raises(ValueError, match=r"\[1, 3\]"):
        GridDiscretizationWrapper(gym.make("CartPole-v1"), bins_per_dim=10)


def test_grid_wrapper_with_bounds_separates_velocities():
    wrapped = GridDiscretizationWrapper(
        gym.make("CartPole-v1"),
        bins_per_dim=10,
        low=-CARTPOLE_HIGH,
        high=CARTPOLE_HIGH,
    )
    states = {
        wrapped._discretize_observation(np.array([0.0, v, 0.0, 0.0]))
        for v in np.linspace(-3, 3, 61)
    }
    assert len(states) == 10


def test_normalized_wrapper_rejects_infinite_bounds():
    with pytest.raises(ValueError, match=r"\[1, 3\]"):
        NormalizedObservationWrapper(gym.make("CartPole-v1"))


def test_normalized_wrapper_with_bounds_is_finite():
    env = NormalizedObservationWrapper(
        gym.make("CartPole-v1"), low=-CARTPOLE_HIGH, high=CARTPOLE_HIGH
    )
    observation, _ = env.reset(seed=0)
    assert np.all(np.isfinite(observation))
    assert np.all((observation >= 0) & (observation <= 1))
