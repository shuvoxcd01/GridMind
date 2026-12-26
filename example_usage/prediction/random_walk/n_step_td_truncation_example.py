"""n-step TD on a time-limited random walk: the book version vs the fixed one.

A 4-step time limit cuts many episodes off before they reach either end.
``NStepTDPredictionSnB`` treats a cutoff as a real end and drops the value of
the state where the episode stopped, so its estimates sink far below the true
values. ``NStepTDPrediction`` still bootstraps after a cutoff and stays close.
"""

import random

from gridmind.algorithms.tabular import NStepTDPrediction, NStepTDPredictionSnB
from gridmind.policies.random_policy import RandomPolicy
import gymnasium as gym
import numpy as np
import rl_worlds  # noqa: F401 (registers gymnasium environments)

random.seed(0)

env = gym.make("rl_worlds/RandomWalk-v0", max_episode_steps=4)
policy = RandomPolicy(num_actions=env.action_space.n)

states = ["A", "B", "C", "D", "E"]
true_values = np.array([1, 2, 3, 4, 5]) / 6

for algorithm_class in (NStepTDPredictionSnB, NStepTDPrediction):
    algorithm = algorithm_class(
        env=env, policy=policy, n=3, step_size=0.02, discount_factor=1.0
    )
    for s in states:
        algorithm.V[s] = 0.5
    algorithm.evaluate_policy(num_episodes=5000)

    estimates = np.array([algorithm.V[s] for s in states])
    rms = np.sqrt(np.mean((estimates - true_values) ** 2))
    print(f"{algorithm_class.__name__}: {estimates.round(3)}, RMS error {rms:.3f}")

print(f"True values: {true_values.round(3)}")
