"""One-step actor-critic on CartPole, learning from rendered RGB frames.

The observation is the rendered (400, 600, 3) image instead of the 4-number
state vector, so the actor is a DiscreteActionCNNPolicy and the critic is a
CNNValueEstimator.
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

# Show the evaluator's results. Use logging.DEBUG to also see per-step gradient norms.
logging.basicConfig(level=logging.INFO)


def make_pixel_cartpole():
    # Replace the state vector with the rendered RGB frame, shape (H, W, C).
    return gym.wrappers.AddRenderObservation(
        gym.make("CartPole-v1", render_mode="rgb_array"), render_only=True
    )


env = make_pixel_cartpole()
observation_shape = env.observation_space.shape
num_actions = env.action_space.n

policy = DiscreteActionCNNPolicy(
    observation_shape=observation_shape, num_actions=num_actions
)
value_estimator = CNNValueEstimator(observation_shape=observation_shape)

algorithm = OneStepActorCritic(
    env=env,
    policy=policy,
    value_estimator=value_estimator,
    policy_step_size=0.0001,
    value_step_size=0.001,
    discount_factor=0.99,
)

performance_evaluator = BasicPerformanceEvaluator(
    env=make_pixel_cartpole(), epoch_eval_interval=50
)
algorithm.register_performance_evaluator(performance_evaluator)

algorithm.train_episodes(num_episodes=5000, prediction_only=False)
