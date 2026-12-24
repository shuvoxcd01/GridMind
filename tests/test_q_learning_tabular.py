import gymnasium as gym
from gridmind.algorithms import QLearningTabular
import numpy as np
import pytest


def test_q_learning_tabular_no_exceptions():
    env = env = gym.make("FrozenLake-v1", desc=None, map_name="4x4", is_slippery=False)
    algorithm = QLearningTabular(env=env)

    try:
        algorithm.train_episodes(
            num_episodes=10, prediction_only=False, save_policy=False
        )
    except Exception as e:
        pytest.fail(f"Training raised an exception: {e}")


# test_q_learning_tabular_no_exceptions()


class MaskedNextStateEnv(gym.Env):
    """State 0: every action moves to state 1 with reward 0.
    State 1: only action 0 is legal; it yields reward -1 and terminates.

    Action masks are reported in info, like Taxi-v3.
    """

    def __init__(self):
        self.observation_space = gym.spaces.Discrete(2)
        self.action_space = gym.spaces.Discrete(2)
        self.state = 0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.state = 0
        return 0, {"action_mask": np.array([1, 1], dtype=np.int8)}

    def step(self, action):
        if self.state == 0:
            self.state = 1
            return (
                1,
                0.0,
                False,
                False,
                {"action_mask": np.array([1, 0], dtype=np.int8)},
            )
        return 1, -1.0, True, False, {"action_mask": np.array([1, 0], dtype=np.int8)}


def test_q_learning_tabular_bootstrap_respects_next_state_action_mask():
    # Q(1, 1) is masked, so it is never updated and stays at its initial 0,
    # above the true legal value Q(1, 0) = -1. The target for Q(0, a) must
    # use the max over legal actions only: 0 + gamma * -1 = -0.9, not 0.
    np.random.seed(0)
    env = MaskedNextStateEnv()
    algorithm = QLearningTabular(
        env=env,
        step_size=0.1,
        discount_factor=0.9,
        q_initializer="zero",
        write_summary=False,
    )
    algorithm.train_episodes(
        num_episodes=2000, prediction_only=False, save_policy=False
    )

    q_table = algorithm.get_state_action_value_fn(force_functional_interface=False)
    assert q_table[1][0] == pytest.approx(-1.0, abs=1e-3)
    for action in range(env.action_space.n):
        assert q_table[0][action] == pytest.approx(-0.9, abs=1e-3)
