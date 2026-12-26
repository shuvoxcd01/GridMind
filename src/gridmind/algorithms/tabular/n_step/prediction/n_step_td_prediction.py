from collections import defaultdict
import itertools
from typing import Optional
from gridmind.algorithms.base_learning_algorithm import BaseLearningAlgorithm

from gridmind.policies.base_policy import BasePolicy
from gridmind.utils.algorithm_util.trajectory import Trajectory
from gymnasium import Env
import numpy as np
from tqdm import tqdm


class NStepTDPrediction(BaseLearningAlgorithm):
    """n-step TD prediction (Sutton & Barto, 2018, Section 7.1) that handles truncation.

    After a time-limit cutoff the target still bootstraps from V(S_T); only a
    real termination ends the return. :class:`NStepTDPredictionSnB` is the
    book version.
    """

    def __init__(
        self,
        env: Env,
        policy: BasePolicy,
        n: int,
        step_size: float = 0.01,
        discount_factor: float = 0.9,
        summary_dir: Optional[str] = None,
        write_summary: bool = False,
    ) -> None:
        super().__init__(
            "N-Step-TD-Prediction",
            env=env,
            summary_dir=summary_dir,
            write_summary=write_summary,
        )
        self.step_size = step_size
        self.V = defaultdict(int)
        self.policy = policy
        self.discount_factor = discount_factor
        self.n = n

    def _get_state_value_fn(self, force_functional_interface: bool = True):
        if not force_functional_interface:
            return self.V

        return lambda s: self.V[s]

    def _get_state_action_value_fn(self, force_functional_interface: bool = True):
        raise NotImplementedError()

    def _get_policy(self):
        return self.policy

    def set_policy(self, policy: BasePolicy, **kwargs):
        raise NotImplementedError()

    def _train_steps(self, num_steps: int, prediction_only: bool, *args, **kwargs):
        raise NotImplementedError()

    def _train_episodes(self, num_episodes: int, prediction_only: bool = True):
        if not prediction_only:
            raise Exception("This is a prediction/evaluation only implementation.")

        trajectory = Trajectory()

        for i_ep in tqdm(range(num_episodes)):
            trajectory.clear()
            T = np.inf
            truncated = False
            obs, info = self.env.reset()

            for t in itertools.count():
                if t < T:
                    action = self.policy.get_action(state=obs)
                    next_obs, reward, terminated, truncated, info = self.env.step(
                        action
                    )
                    trajectory.update_step(
                        state=obs, action=action, reward=reward, timestep=t
                    )
                    trajectory.update_step(
                        state=next_obs, action=None, reward=None, timestep=t + 1
                    )

                    done = terminated or truncated
                    if done:
                        T = t + 1

                    obs = next_obs

                tau = t - self.n + 1

                if tau >= 0:
                    _return = 0
                    for i in range(tau + 1, min(tau + self.n, T) + 1):
                        _return += (
                            self.discount_factor ** (i - tau - 1)
                        ) * trajectory.get_reward(timestep=i)

                    # A time-limit cutoff is not a real end: still bootstrap.
                    boot = min(tau + self.n, T)
                    if boot < T or (truncated and not terminated):
                        _s = trajectory.get_state(timestep=boot)
                        _return += (self.discount_factor ** (boot - tau)) * self.V[_s]

                    state_to_update = trajectory.get_state(timestep=tau)
                    self.V[state_to_update] = self.V[
                        state_to_update
                    ] + self.step_size * (_return - self.V[state_to_update])

                if tau == T - 1:
                    break
