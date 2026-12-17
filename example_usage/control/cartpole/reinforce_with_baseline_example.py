from gridmind.utils.performance_evaluation.basic_performance_evaluator import (
    BasicPerformanceEvaluator,
)
import gymnasium as gym
from gridmind.algorithms import ReinforceWithBaseline
import logging

logging.basicConfig(level=logging.INFO)

env = gym.make("CartPole-v1")

eval_env = gym.make("CartPole-v1", render_mode="rgb_array")
performance_evaluator = BasicPerformanceEvaluator(env=eval_env, epoch_eval_interval=50)
algorithm = ReinforceWithBaseline(
    env=env
)
algorithm.register_performance_evaluator(performance_evaluator)

algorithm.train_episodes(num_episodes=5000, prediction_only=False)
