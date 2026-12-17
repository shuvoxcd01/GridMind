"""Seeding goes through gymnasium's reset(seed=...); Env.seed() no longer exists."""

import gymnasium as gym
import numpy as np

from gridmind.wrappers.env_wrappers.base_gym_wrapper import BaseGymWrapper
from gridmind.wrappers.env_wrappers.normalized_observation_wrapper import (
    NormalizedObservationWrapper,
)


def _first_observation(wrapper_cls, env_id, seed):
    env = wrapper_cls(gym.make(env_id))
    observation, _ = env.reset(seed=seed)
    env.close()
    return observation


def test_base_gym_wrapper_reset_passes_seed():
    a = _first_observation(BaseGymWrapper, "CartPole-v1", seed=3)
    b = _first_observation(BaseGymWrapper, "CartPole-v1", seed=3)
    c = _first_observation(BaseGymWrapper, "CartPole-v1", seed=4)

    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)


def test_normalized_observation_wrapper_reset_passes_seed():
    # MountainCar has finite observation bounds, so normalization is defined.
    a = _first_observation(NormalizedObservationWrapper, "MountainCar-v0", seed=3)
    b = _first_observation(NormalizedObservationWrapper, "MountainCar-v0", seed=3)
    c = _first_observation(NormalizedObservationWrapper, "MountainCar-v0", seed=4)

    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)

