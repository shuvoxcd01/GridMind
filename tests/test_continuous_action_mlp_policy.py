import pytest
import torch

from gridmind.policies.parameterized.continuous_action_mlp_policy import (
    ContinuousActionMLPPolicy,
)

OBSERVATION_SHAPE = (3,)
NUM_ACTIONS = 2


@pytest.fixture
def policy():
    torch.manual_seed(0)
    return ContinuousActionMLPPolicy(OBSERVATION_SHAPE, NUM_ACTIONS)


def test_single_state_statistics_are_unbatched(policy):
    means, stds = policy.get_statistic(torch.randn(*OBSERVATION_SHAPE))

    assert means.shape == (NUM_ACTIONS,)
    assert stds.shape == (NUM_ACTIONS,)


@pytest.mark.parametrize("batch_size", [4, 5])
def test_batch_statistics_match_per_state_statistics(policy, batch_size):
    states = torch.randn(batch_size, *OBSERVATION_SHAPE)

    means, stds = policy.get_statistic(states)

    expected = [policy.get_statistic(state) for state in states]
    expected_means = torch.stack([m for m, _ in expected])
    expected_stds = torch.stack([s for _, s in expected])

    assert means.shape == (batch_size, NUM_ACTIONS)
    assert stds.shape == (batch_size, NUM_ACTIONS)
    torch.testing.assert_close(means, expected_means)
    torch.testing.assert_close(stds, expected_stds)


def test_batch_action_densities_match_per_state_densities(policy):
    states = torch.randn(4, *OBSERVATION_SHAPE)
    actions = torch.randn(4, NUM_ACTIONS)

    densities = policy.get_action_prob(states, actions)

    expected = torch.stack(
        [policy.get_action_prob(s, a) for s, a in zip(states, actions)]
    )
    torch.testing.assert_close(densities, expected)
