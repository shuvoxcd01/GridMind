from typing import Dict
from gridmind.policies.base_policy import BasePolicy
import numpy as np
import torch


class DeterministicLookupPolicy(BasePolicy):
    def __init__(self, lookup_table: Dict[int, int], num_actions: int):
        super().__init__()
        self.lookup_table = lookup_table
        self.num_actions = num_actions

    def get_action(self, state):
        # Convert tensor to int
        if isinstance(state, torch.Tensor):
            state = int(state.item())

        return self.lookup_table.get(state, None)

    def get_action_prob(self, state, action):
        return 1.0 if self.get_action(state) == action else 0.0

    def get_all_action_probabilities(self, states):
        action_probs_list = []
        for state in states:
            greedy_action = self.get_action(state)
            probs = [
                1.0 if a == greedy_action else 0.0 for a in range(self.num_actions)
            ]
            action_probs_list.append(probs)

        return np.array(action_probs_list).squeeze()

    def update(self, state, action):
        raise NotImplementedError
