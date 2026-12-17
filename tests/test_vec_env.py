"""Seeding goes through gymnasium's reset(seed=...); Env.seed() no longer exists."""

import numpy as np
import pytest

from gridmind.utils.vectorization.vec_env import make_env, make_sync_vec_env


def test_make_env_is_seeded():
    def first_observation(seed):
        env = make_env("CartPole-v1", seed=seed, idx=1, capture_video=False)()
        observation, _ = env.reset()
        env.close()
        return observation

    np.testing.assert_array_equal(first_observation(5), first_observation(5))
    assert not np.array_equal(first_observation(5), first_observation(6))


def test_make_env_with_video_builds(tmp_path, monkeypatch):
    # RecordVideo needs render_mode="rgb_array" and moviepy; it writes under ./videos.
    pytest.importorskip("moviepy")
    monkeypatch.chdir(tmp_path)
    env = make_env("CartPole-v1", seed=0, idx=0, capture_video=True)()
    env.reset()
    env.step(env.action_space.sample())
    env.close()


def test_make_sync_vec_env_steps():
    envs = make_sync_vec_env(
        num_envs=2, gym_id="CartPole-v1", seed=0, idx=0, capture_video=False
    )
    observations, _ = envs.reset()
    assert observations.shape == (2, 4)

    envs.step(envs.action_space.sample())
    envs.close()
