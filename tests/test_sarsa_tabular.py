import gymnasium as gym
from gridmind.algorithms import SarsaTabular
import numpy as np
import pytest


def test_q_learning_tabular_no_exceptions():
    env = env = gym.make("FrozenLake-v1", desc=None, map_name="4x4", is_slippery=False)
    algorithm = SarsaTabular(env=env)

    try:
        algorithm.train_episodes(
            num_episodes=10, prediction_only=False, save_policy=False
        )
    except Exception as e:
        pytest.fail(f"Training raised an exception: {e}")


# test_q_learning_tabular_no_exceptions()


class OneStepTerminalEnv(gym.Env):
    """From state 0, every action yields reward 1.0 and terminates in state 1."""

    def __init__(self, num_actions: int = 2):
        self.observation_space = gym.spaces.Discrete(2)
        self.action_space = gym.spaces.Discrete(num_actions)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return 0, {}

    def step(self, action):
        return 1, 1.0, True, False, {}


def test_sarsa_tabular_does_not_bootstrap_from_terminal_state():
    # With random init, Q(terminal) is nonzero; bootstrapping from it would
    # push Q(0, a) towards 1 + gamma * Q(1, a') instead of the true value 1.0.
    np.random.seed(0)
    env = OneStepTerminalEnv()
    algorithm = SarsaTabular(
        env=env,
        step_size=0.1,
        discount_factor=0.9,
        q_initializer="random",
        write_summary=False,
    )
    algorithm.train_episodes(
        num_episodes=2000, prediction_only=False, save_policy=False
    )

    q_table = algorithm.get_state_action_value_fn(force_functional_interface=False)
    for action in range(env.action_space.n):
        assert q_table[0][action] == pytest.approx(1.0, abs=1e-3)
