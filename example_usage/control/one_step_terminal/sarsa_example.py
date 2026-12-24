"""SARSA on a one-step deterministic environment.

Every episode starts in state 0. Any action moves to the terminal state 1
with reward 1, so the true value is Q(0, a) = 1.0 for every action.

With q_initializer="random", the terminal state holds random Q-values. A
correct SARSA update ignores them, because nothing follows a terminal state,
and Q(0, a) converges to 1.0.
"""

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from gridmind.algorithms.tabular.temporal_difference.control.sarsa import SARSA


class OneStepTerminalEnv(gym.Env):
    def __init__(self, num_actions: int = 2):
        self.observation_space = spaces.Discrete(2)
        self.action_space = spaces.Discrete(num_actions)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        return 0, {}

    def step(self, action):
        # obs, reward, terminated, truncated, info
        return 1, 1.0, True, False, {}


np.random.seed(0)

env = OneStepTerminalEnv()
agent = SARSA(env=env, step_size=0.1, discount_factor=0.9, q_initializer="random")

agent.train(num_episodes=2000, save_policy=False)

q_table = agent.get_state_action_value_fn(force_functional_interface=False)

print("Q(terminal, .) =", q_table[1], "(random, never updated)")
for action in range(env.action_space.n):
    print(f"Q(0, {action}) = {q_table[0][action]:.4f}   expected 1.0000")
