"""Show how Taxi's action mask affects tabular Q-learning's bootstrap target.

The agent is trained twice with identical settings:

1. "mask in info": Taxi passes its action mask, so the policy never takes an
   illegal move (e.g. driving into a wall).
2. "mask dropped": the mask is removed from info, so the agent may take
   illegal moves (no-ops costing -1) and learns their values itself.

Knowing the mask should never hurt. But masked actions are never taken, so
their Q-values stay at the initial 0, while every real value in Taxi is
negative. If the bootstrap max_a Q(S', a) ignores the mask, those stale zeros
win the max and corrupt the targets, and run 1 learns a much worse policy.

Both policies are evaluated greedily (with the mask, so evaluation itself
never takes an illegal move).
"""

from gridmind.algorithms.tabular.temporal_difference.control.q_learning import QLearning
import gymnasium as gym
import numpy as np


class DropActionMask(gym.Wrapper):
    """Remove 'action_mask' from info so the agent acts unmasked."""

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        info = {k: v for k, v in info.items() if k != "action_mask"}
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        info = {k: v for k, v in info.items() if k != "action_mask"}
        return obs, reward, terminated, truncated, info


def evaluate(agent, num_episodes=200):
    env = gym.make("Taxi-v3")
    policy = agent.get_policy()
    policy.set_epsilon(0.0)

    returns, successes = [], 0
    for episode in range(num_episodes):
        obs, info = env.reset(seed=10_000 + episode)
        done, episode_return = False, 0.0
        while not done:
            action = policy.get_action(obs, action_mask=info["action_mask"])
            obs, reward, terminated, truncated, info = env.step(action)
            episode_return += reward
            done = terminated or truncated
        returns.append(episode_return)
        successes += terminated

    env.close()
    return np.mean(returns), successes / num_episodes


runs = {
    "mask in info": gym.make("Taxi-v3"),
    "mask dropped": DropActionMask(gym.make("Taxi-v3")),
}

for name, env in runs.items():
    np.random.seed(0)
    env.reset(seed=0)
    env.action_space.seed(0)

    agent = QLearning(env=env, step_size=0.1, epsilon=0.1, q_initializer="zero")
    agent.train_episodes(num_episodes=2000, prediction_only=False, save_policy=False)

    mean_return, success_rate = evaluate(agent)

    print(f"\n[{name}]")
    print(f"  Greedy mean return:  {mean_return:.2f}")
    print(f"  Greedy success rate: {success_rate:.1%}")

    env.close()
