"""Compare the action probabilities the epsilon-greedy policy reports under
Taxi's action mask with how often it actually picks each action.

The policy samples only valid actions, so the empirical frequencies are a
proper distribution. If the reported probabilities disagree with them (masked
actions get a non-zero probability, the total exceeds 1), get_action_prob is
wrong for masked environments.
"""

from gridmind.algorithms.tabular.temporal_difference.control.q_learning import QLearning
import gymnasium as gym
import numpy as np

np.random.seed(0)

env = gym.make("Taxi-v3")
agent = QLearning(env=env, step_size=0.1, epsilon=0.4, q_initializer="random")
agent.train_episodes(num_episodes=2000, prediction_only=False, save_policy=False)

policy = agent.get_policy()
policy.set_epsilon(0.4)

obs, info = env.reset(seed=0)
action_mask = info["action_mask"]

reported = policy.get_all_action_probabilities([obs], action_mask=action_mask)

num_samples = 100_000
counts = np.zeros(env.action_space.n)
for _ in range(num_samples):
    counts[policy.get_action(obs, action_mask=action_mask)] += 1
empirical = counts / num_samples

np.set_printoptions(precision=4, suppress=True)
print(f"State: {obs}, epsilon: {policy.get_epsilon()}")
print(f"Action mask:            {action_mask}")
print(f"Reported probabilities: {reported}  (sum = {reported.sum():.4f})")
print(f"Empirical frequencies:  {empirical}  (sum = {empirical.sum():.4f})")

env.close()
