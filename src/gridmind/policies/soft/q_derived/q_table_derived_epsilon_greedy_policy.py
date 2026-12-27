from typing import Dict, Optional
from gridmind.policies.soft.q_derived.base_q_derived_soft_policy import (
    BaseQDerivedSoftPolicy,
)
from gymnasium import Space
import numpy as np


class QTableDerivedEpsilonGreedyPolicy(BaseQDerivedSoftPolicy):
    def __init__(
        self,
        q_table: Dict,
        num_actions: int,
        action_space: Optional[Space] = None,
        epsilon: float = 0.1,
        allow_decay: bool = True,
        epsilon_min: float = 0.001,
        decay_rate: float = 0.01,
    ) -> None:
        super().__init__(Q=q_table, epsilon=epsilon, num_actions=num_actions)
        self.action_space = action_space
        self.allow_decay = allow_decay
        self.epsilon_min = epsilon_min
        self.decay_rate = decay_rate

        assert epsilon >= 0 and epsilon <= 1, "epsilon must be in rage 0 to 1."
        assert (
            num_actions == self.action_space.n
            if self.action_space is not None
            else True
        ), "Provided num_actions does not match with number of actions in the provided action_space."

    def update(self, state, action):
        raise Exception(
            "This policy is derived from q_table. Instead of directly updating the action to take in a state, please update the state-action value. Use update_q method instead."
        )

    def update_q(self, state, action, value: float):
        self.Q[state][action] = value

    def _get_greedy_action(self, state, action_mask=None):
        if action_mask is not None:
            q_values = self.Q[state]
            masked_q_values = np.where(action_mask, q_values, -np.inf)
            action = np.argmax(masked_q_values)
        else:
            action = np.argmax(self.Q[state])

        assert (
            action in self.action_space if self.action_space is not None else True
        ), "Action not in action space!!"

        return action

    def set_epsilon(self, value: float):
        if value < self.epsilon_min:
            self.logger.warning(
                "Trying to set epsilon value less than epsilon_min. Setting epsilon=epsilon_min"
            )
            value = self.epsilon_min

        super().set_epsilon(value)

    def decay_epsilon(self):
        if not self.allow_decay:
            self.logger.warning("Epsilon decay is not allowed.")
            return

        # Clamp, so the last step lands on epsilon_min instead of stopping
        # short of it.
        self.set_epsilon(value=max(self.epsilon - self.decay_rate, self.epsilon_min))

    def get_q_values(self, state, action_mask=None):
        q_values = self.Q[state]

        if action_mask is not None:
            masked_q_values = np.where(action_mask, q_values, -np.inf)
            return masked_q_values

        return q_values

    def get_q_value(self, state, action, action_mask=None):
        q_values = self.get_q_values(state, action_mask=action_mask)
        return q_values[action]
