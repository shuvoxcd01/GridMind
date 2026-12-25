import pytest
import torch

from gridmind.policies.parameterized.continuous_action_mlp_policy import (
    ContinuousActionMLPPolicy,
)
from gridmind.policies.parameterized.discrete_action_mlp_policy import (
    DiscreteActionMLPPolicy,
)

NUM_ACTIONS = 3

# (policy class, number of network outputs for NUM_ACTIONS)
POLICIES = [
    pytest.param(DiscreteActionMLPPolicy, NUM_ACTIONS, id="discrete"),
    pytest.param(ContinuousActionMLPPolicy, 2 * NUM_ACTIONS, id="continuous"),
]


@pytest.mark.parametrize("policy_cls, num_outputs", POLICIES)
@pytest.mark.parametrize("num_hidden_layers", [1, 2])
def test_unequal_hidden_widths_are_rejected(policy_cls, num_outputs, num_hidden_layers):
    with pytest.raises(ValueError, match="in_features"):
        policy_cls(
            (4,),
            NUM_ACTIONS,
            num_hidden_layers=num_hidden_layers,
            in_features=32,
            out_features=16,
        )


@pytest.mark.parametrize("policy_cls, num_outputs", POLICIES)
@pytest.mark.parametrize("num_hidden_layers", [0, 2])
@pytest.mark.parametrize("observation_shape", [(4,), (2, 5)])
def test_single_observation_is_unbatched(
    policy_cls, num_outputs, num_hidden_layers, observation_shape
):
    torch.manual_seed(0)
    policy = policy_cls(
        observation_shape, NUM_ACTIONS, num_hidden_layers=num_hidden_layers
    )

    out = policy(torch.randn(*observation_shape))

    assert out.shape == (num_outputs,)


@pytest.mark.parametrize("policy_cls, num_outputs", POLICIES)
@pytest.mark.parametrize("num_hidden_layers", [0, 2])
@pytest.mark.parametrize("observation_shape", [(4,), (2, 5)])
def test_batch_matches_per_observation_outputs(
    policy_cls, num_outputs, num_hidden_layers, observation_shape
):
    torch.manual_seed(0)
    policy = policy_cls(
        observation_shape, NUM_ACTIONS, num_hidden_layers=num_hidden_layers
    )
    observations = torch.randn(8, *observation_shape)

    out = policy(observations)

    assert out.shape == (8, num_outputs)
    torch.testing.assert_close(out, torch.stack([policy(o) for o in observations]))
