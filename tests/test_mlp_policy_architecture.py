import pytest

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
