from gridmind.policies.parameterized.base_parameterized_policy import (
    BaseParameterizedPolicy,
)
from torch import nn
import torch
import torch.nn.functional as F


class DiscreteActionCNNPolicy(BaseParameterizedPolicy):
    def __init__(
        self,
        observation_shape: tuple,
        num_actions: int,
    ):
        super().__init__(observation_shape=observation_shape, num_actions=num_actions)

        H, W, C = observation_shape

        # Convolutional layers
        self.conv1 = nn.Conv2d(in_channels=C, out_channels=32, kernel_size=8, stride=4)
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=4, stride=2)
        self.conv3 = nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1)

        # Calculate the flattened size of the output after the convolutional layers
        test_input = torch.zeros(1, *observation_shape)  # Batch size 1
        conv_out_size = self._get_conv_output_size(test_input)

        # Fully connected layers
        self.fc1 = nn.Linear(conv_out_size, 512)
        self.fc2 = nn.Linear(512, num_actions)

    def _get_conv_output_size(self, x):
        """Helper function to compute the size of the flattened output after convolutions."""
        x = x.permute(0, 3, 1, 2)  # (N, H, W, C) -> (N, C, H, W), same as forward()
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        # reshape, not view: the permuted input makes the conv output non-contiguous
        return x.reshape(1, -1).size(1)

    def forward(self, x):
        # Accept a single (H, W, C) state as well as an (N, H, W, C) batch.
        is_single_state = x.ndim == 3
        if is_single_state:
            x = x.unsqueeze(0)

        x = x.permute(0, 3, 1, 2)  # (N, H, W, C) -> (N, C, H, W)
        x = x / 255.0  # Scale raw 0-255 pixel values to [0, 1]

        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = x.reshape(x.size(0), -1)  # Flatten
        x = F.relu(self.fc1(x))
        logits = self.fc2(x)

        # A single state gives (num_actions,), like DiscreteActionMLPPolicy.
        return logits.squeeze(0) if is_single_state else logits

    def get_action(self, state):
        action_probs = self.forward(state)

        action_probs = F.softmax(action_probs, dim=-1)

        action = torch.multinomial(action_probs, num_samples=1).detach().cpu().item()

        return action

    def get_action_prob(self, state, action):
        action_probs = self.forward(state)

        action_probs = F.softmax(action_probs, dim=-1)

        return action_probs[action]

    def get_log_action_prob(self, state: torch.Tensor, action: int) -> torch.Tensor:
        logits = self.forward(state)
        log_probs = F.log_softmax(logits, dim=-1)
        return log_probs[action]

    def get_all_action_probabilities(self, states):
        action_probs = self.forward(states)

        action_probs = F.softmax(action_probs, dim=-1)

        return action_probs

    def update(self, state, action, value):
        pass
