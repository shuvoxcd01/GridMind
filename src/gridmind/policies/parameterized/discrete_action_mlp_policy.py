from gridmind.policies.parameterized.base_parameterized_policy import (
    BaseParameterizedPolicy,
)
from torch import nn
import math
import torch
import torch.nn.functional as F


class DiscreteActionMLPPolicy(BaseParameterizedPolicy):
    def __init__(
        self,
        observation_shape: tuple,
        num_actions: int,
        num_hidden_layers: int = 0,
        in_features: int = 16,
        out_features: int = 16,
        use_bias: bool = True,
    ):
        super().__init__(observation_shape=observation_shape, num_actions=num_actions)

        if num_hidden_layers > 0 and in_features != out_features:
            raise ValueError(
                f"in_features ({in_features}) must equal out_features "
                f"({out_features}): both are the hidden-layer width."
            )

        num_input_features = math.prod(observation_shape)
        self.observation_ndim = len(observation_shape)
        self.num_hidden_layers = num_hidden_layers
        self.in_features = in_features
        self.out_features = out_features
        self.hidden_layers = nn.ModuleList()

        if self.num_hidden_layers <= 0:
            self.linear_out = nn.Linear(
                in_features=num_input_features, out_features=num_actions, bias=use_bias
            )

        else:
            self.hidden_layers.append(
                nn.Sequential(
                    nn.Linear(
                        in_features=num_input_features,
                        out_features=self.out_features,
                        bias=use_bias,
                    ),
                    nn.ReLU(),
                )
            )

            for _ in range(self.num_hidden_layers - 1):
                self.hidden_layers.append(self._create_hidden_layer(use_bias=use_bias))

            self.linear_out = nn.Linear(
                in_features=self.in_features, out_features=num_actions, bias=use_bias
            )

    def _create_hidden_layer(self, use_bias: bool):
        return nn.Sequential(
            nn.Linear(self.in_features, self.out_features, bias=use_bias), nn.ReLU()
        )

    def forward(self, x):
        # Flatten the observation dimensions only, keeping any leading batch
        # dimension: (*obs_shape) -> (n,) and (B, *obs_shape) -> (B, n).
        x = x.reshape(*x.shape[: x.dim() - self.observation_ndim], -1)
        for hidden_layer in self.hidden_layers:
            x = hidden_layer(x)

        out = self.linear_out(x)

        return out

    def get_action(self, state):
        action_probs = self.forward(state)

        action_probs = F.softmax(action_probs, dim=-1)

        action = torch.multinomial(action_probs, num_samples=1).detach().cpu().item()

        return action

    def get_actions(self, states):
        action_probs = self.forward(states)

        action_probs = F.softmax(action_probs, dim=-1)

        actions = torch.multinomial(action_probs, num_samples=1)

        return actions

    def get_action_prob(self, state, action):
        action_probs = self.forward(state)

        action_probs = F.softmax(action_probs, dim=-1)

        return action_probs[..., action]

    def get_log_action_prob(self, state: torch.Tensor, action: int) -> torch.Tensor:
        logits = self.forward(state)
        log_probs = F.log_softmax(logits, dim=-1)
        return log_probs[..., action]

    def get_all_action_probabilities(self, states):
        action_probs = self.forward(states)

        action_probs = F.softmax(action_probs, dim=-1)

        return action_probs

    def update(self, state, action, value):
        pass
