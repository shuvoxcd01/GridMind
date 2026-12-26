"""n-step SARSA on FrozenLake. ``NStepSARSASnB`` is the Sutton & Barto version: it treats a time-limit cutoff as a real end."""

from gridmind.algorithms.tabular import NStepSARSASnB
from gridmind.utils.vis_util import print_state_action_values
import gymnasium as gym
import logging

logging.basicConfig(level=logging.INFO)

# FrozenLake cuts episodes off after 100 steps.
env = gym.make("FrozenLake-v1", desc=None, map_name="4x4", is_slippery=False)
# Random initial Q-values break the ties between untried actions; with all zeros
# the greedy choice is always action 0 and the agent rarely finds the goal.
agent = NStepSARSASnB(
    env=env, n=4, step_size=0.1, discount_factor=0.99, q_initializer="random"
)

agent.optimize_policy(num_episodes=2000)

q_values = agent.get_state_action_value_fn(force_functional_interface=False)
print_state_action_values(q_table=q_values)

policy = agent._get_policy()

env = gym.make(
    "FrozenLake-v1", desc=None, map_name="4x4", is_slippery=False, render_mode="human"
)

obs, _ = env.reset()

for step in range(100):
    action = policy.get_action_deterministic(state=obs)
    next_obs, reward, terminated, truncated, _ = env.step(action=action)
    if reward > 0:
        print(f"reward: {reward}")
    obs = next_obs
    env.render()

    if terminated or truncated:
        obs, _ = env.reset()

env.close()
