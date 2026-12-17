from gridmind.algorithms import ActorCritic
from gridmind.policies.parameterized.discrete_action_cnn_policy import (
    DiscreteActionCNNPolicy,
)
from gridmind.value_estimators.state_value_estimators.cnn_value_estimator import (
    CNNValueEstimator,
)
import gymnasium as gym
import pytest


def test_actor_critic_no_exceptions():
    env = gym.make("CartPole-v1")

    algorithm = ActorCritic(env=env, write_summary=False)

    try:
        algorithm.train_episodes(
            num_episodes=10, prediction_only=False, save_policy=False
        )
    except Exception as e:
        pytest.fail(f"Training raised an exception: {e}")


def make_small_pixel_cartpole(max_episode_steps: int):
    env = gym.wrappers.AddRenderObservation(
        gym.make(
            "CartPole-v1", render_mode="rgb_array", max_episode_steps=max_episode_steps
        ),
        render_only=True,
    )
    # Downsample the (400, 600, 3) frame to (80, 120, 3) to keep the networks small.
    return gym.wrappers.TransformObservation(
        env,
        lambda frame: frame[::5, ::5],
        gym.spaces.Box(0, 255, (80, 120, 3), dtype=env.observation_space.dtype),
    )


def test_actor_critic_with_cnn_policy_and_value_estimator_no_exceptions():
    env = make_small_pixel_cartpole(max_episode_steps=20)
    observation_shape = env.observation_space.shape

    algorithm = ActorCritic(
        env=env,
        policy=DiscreteActionCNNPolicy(observation_shape, env.action_space.n),
        value_estimator=CNNValueEstimator(observation_shape),
        write_summary=False,
    )

    try:
        algorithm.train_episodes(
            num_episodes=2, prediction_only=False, save_policy=False
        )
    except Exception as e:
        pytest.fail(f"Training raised an exception: {e}")
