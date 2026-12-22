"""One-step actor-critic on MiniGrid, learning from RGB images.

The observation is a top-down RGB image of the whole grid, so the actor is a
DiscreteActionCNNPolicy and the critic is a CNNValueEstimator. In the 5x5
empty room with 8-pixel tiles, the image has shape (40, 40, 3) and shows
everything the agent needs: walls, goal, and its own position and direction.

The reward is sparse: reaching the goal gives 1 - 0.9 * (steps / max_steps),
and every other step gives 0. A random policy already reaches the goal in
about 40% of episodes, so there is a learning signal from the start. With the
settings below the evaluated return rises from ~0.55 to ~0.95 within about
1300 episodes, i.e. the goal is reached in ~5 steps, close to the shortest
path. The 2000 episodes take under a minute on CPU.

Requires the `minigrid` package (part of the `examples` extra).
"""

from gridmind.algorithms import OneStepActorCritic
from gridmind.policies.parameterized.discrete_action_cnn_policy import (
    DiscreteActionCNNPolicy,
)
from gridmind.utils.performance_evaluation.basic_performance_evaluator import (
    BasicPerformanceEvaluator,
)
from gridmind.value_estimators.state_value_estimators.cnn_value_estimator import (
    CNNValueEstimator,
)
import gymnasium as gym
import logging
import minigrid  # noqa: F401  (registers the MiniGrid environments)
from minigrid.wrappers import ImgObsWrapper, RGBImgObsWrapper

# Show the evaluator's results. Use logging.DEBUG to also see per-step gradient norms.
logging.basicConfig(level=logging.INFO)

# MiniGrid has 7 actions, but in an empty room only the first three do
# anything: 0 = turn left, 1 = turn right, 2 = move forward. The others
# (pick up, drop, toggle, done) only waste exploration, so the policy is
# built over actions 0-2.
NUM_ACTIONS = 3


def make_pixel_minigrid():
    env = gym.make("MiniGrid-Empty-5x5-v0")
    # Replace the default symbolic observation with an RGB image of the
    # full grid, 8 pixels per tile: (5 * 8, 5 * 8, 3) = (40, 40, 3).
    env = RGBImgObsWrapper(env, tile_size=8)
    # Keep only the image from the observation dict.
    return ImgObsWrapper(env)


env = make_pixel_minigrid()
observation_shape = env.observation_space.shape

policy = DiscreteActionCNNPolicy(
    observation_shape=observation_shape, num_actions=NUM_ACTIONS
)
value_estimator = CNNValueEstimator(observation_shape=observation_shape)

# The step sizes are larger than in the state-vector examples: rewards are
# sparse and at most 1, so the TD errors are small. At 1e-3 the policy
# barely moves in 1000 episodes; at 3e-2 it collapses onto a single action.
algorithm = OneStepActorCritic(
    env=env,
    policy=policy,
    value_estimator=value_estimator,
    policy_step_size=0.01,
    value_step_size=0.01,
    discount_factor=0.99,
)

performance_evaluator = BasicPerformanceEvaluator(
    env=make_pixel_minigrid(), epoch_eval_interval=100
)
algorithm.register_performance_evaluator(performance_evaluator)

algorithm.train_episodes(num_episodes=2000, prediction_only=False)
