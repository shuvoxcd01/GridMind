from gridmind.algorithms.tabular.temporal_difference.control.q_learning import QLearning
from gridmind.utils.vis_util import print_state_action_values
import gymnasium as gym

env = gym.make("Taxi-v3")
agent = QLearning(env=env, step_size=0.1, q_initializer="random")

agent.optimize_policy(num_episodes=10000)

q_table = agent.get_state_action_value_fn(force_functional_interface=False)
print(f"Number of states visited: {len(q_table.keys())}")
print_state_action_values(q_table, filename="taxi_qtable_q_learning.txt")

policy = agent._get_policy()

env.close()

env = gym.make("Taxi-v3", render_mode="human", max_episode_steps=25)

obs, info = env.reset()

for step in range(100):
    action = policy.get_action_deterministic(state=obs, action_mask=info["action_mask"])
    next_obs, reward, terminated, truncated, info = env.step(action=action)
    print("Reward: ", reward)
    obs = next_obs
    env.render()

    if terminated or truncated:
        obs, info = env.reset()

env.close()
