"""Show the divergence detector on negative returns, before and after the fix.

Q-learning is trained on Taxi twice with identical settings and seeds, each
time with an AvgReturnBasedDivergenceDetector that stops training on
divergence:

1. "old rule": the detector's previous check, current < previous * threshold.
   Its old default (skip_below_return=0.0) skipped every negative return, which
   switched it off on Taxi, so it is run with skipping disabled here.
2. "new rule": the current detector, which flags a drop of more than
   (1 - threshold) * |previous|, and skips nothing by default.

Taxi returns start far below zero and rise as the agent learns. For negative
numbers, "previous * 0.5" is *above* the previous return, so the old rule calls
it divergence unless the return improves by at least half (e.g. -100 must reach
-50). Early on it does; once learning slows, a genuine improvement such as
-14.3 -> -11.6 stops training and rolls back the last epoch. The new rule only
stops on a real drop.

Taxi's action mask is removed so the detector's evaluator, which doesn't pass a
mask, acts in the same action space the agent learned in.
"""

import logging
import random

import gymnasium as gym
import numpy as np

from gridmind.algorithms.tabular.temporal_difference.control.q_learning import QLearning
from gridmind.utils.divergence.avg_return_based_divergence_detector import (
    AvgReturnBasedDivergenceDetector,
)
from gridmind.utils.performance_evaluation.basic_performance_evaluator import (
    BasicPerformanceEvaluator,
)

SEED = 0
NUM_EPISODES = 5000  # 10 epochs of 500; the detector checks after each one
EVAL_EPISODES = 100


class DropActionMask(gym.Wrapper):
    """Remove 'action_mask' from info so the agent acts unmasked."""

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        info.pop("action_mask", None)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        info.pop("action_mask", None)
        return obs, reward, terminated, truncated, info


class RecordingDetector(AvgReturnBasedDivergenceDetector):
    """The current detector, recording the return of every check."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.history = []

    def detect_divergence(self):
        diverged = super().detect_divergence()
        self.history.append(self.current_avg_return)
        return diverged


class OldRuleDetector(RecordingDetector):
    """The detector's check as it was before the fix."""

    def detect_divergence(self):
        self.step += 1
        if self.step <= self.skip_steps:
            return False

        self.prev_avg_return = self.current_avg_return
        result = self.performance_evaluator.evaluate_performance()
        avg_return = result["Avg Episode Return"]
        self.current_avg_return = avg_return
        self.history.append(avg_return)

        if self.prev_avg_return is None:
            return False
        if avg_return < self.skip_below_return:
            return False
        return avg_return < self.prev_avg_return * self.divergence_threshold


def train(detector_cls, **detector_kwargs):
    random.seed(SEED)
    np.random.seed(SEED)

    env = DropActionMask(gym.make("Taxi-v3"))
    env.reset(seed=SEED)
    agent = QLearning(env=env)

    eval_env = DropActionMask(gym.make("Taxi-v3"))
    eval_env.reset(seed=SEED + 1)
    evaluator = BasicPerformanceEvaluator(
        env=eval_env,
        policy_retriever_fn=agent._get_policy,
        preprocessor_fn=agent._preprocess,
        num_episodes=EVAL_EPISODES,
    )
    detector = detector_cls(performance_evaluator=evaluator, **detector_kwargs)
    agent.register_divergence_detector(detector)

    agent.train_episodes(NUM_EPISODES, prediction_only=False, save_policy=False)
    return detector.history


logging.disable(logging.WARNING)  # hide the per-evaluation and divergence logs

runs = {
    "old rule": train(OldRuleDetector, skip_below_return=-np.inf),
    "new rule": train(RecordingDetector),
}

epoch_size = NUM_EPISODES // 10
for name, history in runs.items():
    trained = len(history) * epoch_size
    print(f"\n{name}: trained {trained} of {NUM_EPISODES} episodes")
    for check, avg_return in enumerate(history, start=1):
        print(f"  after {check * epoch_size:5d} episodes: avg return {avg_return:8.1f}")
    if trained < NUM_EPISODES:
        prev, last = history[-2], history[-1]
        change = "an improvement" if last > prev else "a drop"
        print(f"  stopped: {prev:.1f} -> {last:.1f} was {change}")
