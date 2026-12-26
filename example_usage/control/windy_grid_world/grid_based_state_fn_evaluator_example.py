"""Watch Q-learning's state values form on Windy Grid World, epoch by epoch.

``GridBasedStateFnEvaluator`` runs the current policy after every epoch and
appends a table of V(s) to a file, headed by the evaluation number, the
episodes trained so far and the evaluation episodes' mean return and length.
Rows are the grid row and columns are the grid column; cells the policy didn't
visit show N/A. Q-learning learns only
Q(s, a), so the evaluator turns it into V(s) = sum_a pi(a|s) Q(s, a) using the
policy and ``actions``. An algorithm that learns V can pass
``state_value_fn_retriever`` instead.
"""

from gridmind.algorithms.tabular.temporal_difference.control.q_learning import QLearning
from gridmind.utils.performance_evaluation.grid_based_state_fn_evaluator import (
    GridBasedStateFnEvaluator,
)
import rl_worlds  # noqa: F401 (registers gymnasium environments)
import gymnasium as gym
import os

FILENAME = "windy_grid_world_state_values.txt"

env = gym.make("rl_worlds/WindyGridWorld-v0")
agent = QLearning(env=env, step_size=0.5, discount_factor=1.0)

# The grid has no time limit; cap evaluation episodes so an untrained policy
# that never reaches the goal can't run forever.
eval_env = gym.make("rl_worlds/WindyGridWorld-v0", max_episode_steps=200)
evaluator = GridBasedStateFnEvaluator(
    env=eval_env,
    policy_retriever_fn=agent.get_policy,
    num_episodes=5,
    epoch_eval_interval=100,
    action_value_fn_retriever=agent.get_state_action_value_fn,
    actions=list(range(env.action_space.n)),
    feature_x_idx=0,  # observation is (row, column)
    feature_y_idx=1,
    x_axis_name="Row",
    y_axis_name="Column",
    filename=FILENAME,
)
agent.register_performance_evaluator(evaluator)

# The evaluator appends, so start from an empty file.
if os.path.exists(FILENAME):
    os.remove(FILENAME)

agent.train(num_episodes=500, save_policy=False)
env.close()

print(f"One value table per epoch written to {FILENAME}. The last one:\n")
with open(FILENAME) as file:
    tables = file.read().strip().split("\n\n")
print(tables[-1])

env = gym.make("rl_worlds/WindyGridWorld-v0", render_mode="ansi")
policy = agent.get_policy()

obs, _ = env.reset()
done = False
_return = 0

while not done:
    action = policy.get_action_deterministic(state=obs)
    obs, reward, terminated, truncated, _ = env.step(action)
    done = terminated or truncated
    _return += reward

print(f"Greedy return: {_return}")
env.close()
