"""n-step TD prediction of a random policy on FrozenLake.

``NStepTDPrediction`` still bootstraps after a time-limit cutoff.
"""

from gridmind.algorithms.tabular import NStepTDPrediction
from gridmind.policies.random_policy import RandomPolicy
from gridmind.utils.vis_util import print_value_table
import gymnasium as gym

# FrozenLake cuts episodes off after 100 steps.
env = gym.make("FrozenLake-v1", desc=None, map_name="4x4", is_slippery=False)
policy = RandomPolicy(num_actions=env.action_space.n)

algorithm = NStepTDPrediction(
    env=env, policy=policy, n=4, step_size=0.05, discount_factor=0.99
)
algorithm.evaluate_policy(num_episodes=5000)

V = algorithm.get_state_value_fn(force_functional_interface=False)
states = range(env.observation_space.n)
print_value_table(
    feature1=[s // 4 for s in states],
    feature2=[s % 4 for s in states],
    state_values=[V[s] for s in states],
    feature1_name="Row",
    feature2_name="Column",
)
