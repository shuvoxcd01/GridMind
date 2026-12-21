from gridmind.algorithms.tabular.monte_carlo.monte_carlo_off_policy import (
    MonteCarloOffPolicy,
)
import rl_worlds  # noqa: F401 (registers gymnasium environments)
import gymnasium as gym

env = gym.make("rl_worlds/GridWorld-v0")

agent = MonteCarloOffPolicy(env=env)

agent.train_episodes(num_episodes=10000)

policy = agent.get_policy()

env = gym.make("rl_worlds/GridWorld-v0", render_mode="ansi")

obs, _ = env.reset()
done = False
_return = 0

while not done:
    env.render()
    action = policy.get_action(obs)
    next_obs, reward, termination, truncation, info = env.step(action)
    done = termination or truncation
    obs = next_obs
    _return += reward

print(_return)
