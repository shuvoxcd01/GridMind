"""n-step TD prediction of a random policy on Taxi.

``NStepTDPredictionSnB`` is the Sutton & Barto version: it treats a time-limit cutoff as a real end.
So the states near the cutoff look better than they are.
"""

from gridmind.algorithms.tabular import NStepTDPredictionSnB
from gridmind.policies.random_policy import RandomPolicy
import gymnasium as gym
import numpy as np

# Taxi cuts episodes off after 200 steps; a random policy hits that limit in
# almost every episode.
env = gym.make("Taxi-v3")
policy = RandomPolicy(num_actions=env.action_space.n)

algorithm = NStepTDPredictionSnB(
    env=env, policy=policy, n=8, step_size=0.05, discount_factor=0.9
)
algorithm.evaluate_policy(num_episodes=1000)

V = algorithm.get_state_value_fn(force_functional_interface=False)
values = np.array(list(V.values()))
# A random policy moves (-1) two thirds of the time and tries an illegal
# pickup or dropoff (-10) the rest, about -4 per step. With gamma 0.9 most
# state values should be near -4 / (1 - 0.9) = -40.
print(f"Visited states: {len(values)}")
print(f"Mean state value: {values.mean():.2f}")
print(f"Min / max state value: {values.min():.2f} / {values.max():.2f}")
