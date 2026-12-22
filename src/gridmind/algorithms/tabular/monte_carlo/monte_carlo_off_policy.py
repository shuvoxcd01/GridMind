from collections import defaultdict
from typing import Optional
from gridmind.algorithms.base_learning_algorithm import BaseLearningAlgorithm

from gridmind.policies.base_policy import BasePolicy
from gridmind.policies.random_policy import RandomPolicy
from gridmind.policies.soft.stochastic_start_epsilon_greedy_policy import (
    StochasticStartEpsilonGreedyPolicy,
)
from gridmind.utils.algorithm_util.episode_collector import collect_episode
from gridmind.utils.algorithm_util.trajectory import Trajectory
from gymnasium import Env
import numpy as np
from tqdm import tqdm


class MonteCarloOffPolicy(BaseLearningAlgorithm):
    """
    Monte Carlo Off-policy Control

    This implementation differs from Sutton and Barto's approach
    as outlined in Reinforcement Learning: An Introduction (Second Edition, Chapter 5).
    The Off-policy Monte Carlo control algorithm in the book focuses on a greedy policy,
    resulting in a binary action probability for the target (greedy) policy (either 1 or 0).
    This can negatively impact exploration.

    In contrast, this implementation accommodates the use of soft policies,
    allowing the action probabilities of the target policy to be non-binary.
    This facilitates more effective exploration.
    """

    def __init__(
        self,
        env: Env,
        target_policy: Optional[BasePolicy] = None,
        behavior_policy: Optional[BasePolicy] = None,
        discount_factor: float = 0.9,
        summary_dir: Optional[str] = None,
        write_summary: bool = False,
    ) -> None:
        super().__init__(
            name="MCPolicyControl(off-policy)",
            env=env,
            summary_dir=summary_dir,
            write_summary=write_summary,
        )
        self.num_actions = self.env.action_space.n
        self.actions = list(range(self.num_actions))

        self.q_values = defaultdict(lambda: np.random.rand(self.num_actions))

        self.C = defaultdict(lambda: np.zeros(self.num_actions))
        self.target_policy = (
            target_policy
            if target_policy is not None
            else StochasticStartEpsilonGreedyPolicy(num_actions=self.num_actions)
        )
        self.behavior_policy = (
            behavior_policy
            if behavior_policy is not None
            else RandomPolicy(num_actions=self.num_actions)
        )

        self.discount_factor = discount_factor

    def _get_policy(self):
        return self.target_policy

    def _train_steps(self, num_steps: int, prediction_only: bool, *args, **kwargs):
        raise NotImplementedError()

    def _train_episodes(self, num_episodes: int, prediction_only: bool = False):
        trajectory = Trajectory()

        for _ in tqdm(range(num_episodes)):
            collect_episode(
                env=self.env, policy=self.behavior_policy, trajectory=trajectory
            )

            discounted_return = 0.0
            W = 1

            for timestep in reversed(range(trajectory.get_trajectory_length())):
                state, action, reward = trajectory.get_step(timestep)
                discounted_return = self.discount_factor * discounted_return + reward
                self.C[state][action] = self.C[state][action] + W
                self.q_values[state][action] = self.q_values[state][action] + (
                    W / self.C[state][action]
                ) * (discounted_return - self.q_values[state][action])

                if not prediction_only:
                    greedy_action = np.argmax(self.q_values[state])
                    self.target_policy.update(state=state, action=greedy_action)

                target_policy_action_prob = self.target_policy.get_action_prob(
                    state=state, action=action
                )
                behavior_policy_action_prob = self.behavior_policy.get_action_prob(
                    state=state, action=action
                )

                W = W * (target_policy_action_prob / behavior_policy_action_prob)

                if W == 0:
                    break

        self.target_policy.q_values = self.q_values

    def _get_state_value_fn(self, force_functional_interface: bool = True):
        raise Exception(
            f"{self.name} computes only state-action values. Use _get_state_action_value_fn() to get state-action values."
        )

    def _get_state_action_value_fn(self, force_functional_interface: bool = True):
        if not force_functional_interface:
            return self.q_values

        return lambda s, a: self.q_values[s][a]

    def set_policy(self, policy: BasePolicy, **kwargs):
        _type = kwargs.pop("_type", "target")
        if kwargs:
            raise TypeError(
                f"{self.name}.set_policy() got unexpected keyword argument(s): "
                f"{', '.join(kwargs)}"
            )
        if _type is None:
            _type = "target"

        if _type.lower() == "target":
            self.target_policy = policy
        elif _type.lower() == "behavior":
            self.behavior_policy = policy
        else:
            raise ValueError(
                f"For {self.name} '_type' must be either 'target' or 'behavior', got {_type!r}"
            )
