import pytest
import torch

from gridmind.value_estimators.action_value_estimators.action_value_estimator import (
    ActionValueEstimator,
)
from gridmind.value_estimators.state_value_estimators.nn_value_estimator_linear import (
    NNValueEstimatorLinear,
)
from gridmind.value_estimators.state_value_estimators.nn_value_estimator_multilayer import (
    NNValueEstimatorMultilayer,
)

ESTIMATORS = [
    pytest.param(lambda shape: NNValueEstimatorLinear(shape), 1, id="linear"),
    pytest.param(
        lambda shape: NNValueEstimatorMultilayer(shape, num_hidden_layers=2),
        1,
        id="multilayer",
    ),
    pytest.param(
        lambda shape: ActionValueEstimator(
            shape, num_hidden_layers=1, num_actions=3, use_bias=True
        ),
        3,
        id="action_value",
    ),
]


@pytest.mark.parametrize("observation_shape", [(4,), (2, 5)])
@pytest.mark.parametrize("make_estimator, num_outputs", ESTIMATORS)
def test_single_observation_is_unbatched(
    make_estimator, num_outputs, observation_shape
):
    torch.manual_seed(0)
    estimator = make_estimator(observation_shape)

    out = estimator(torch.randn(observation_shape))

    assert out.shape == (num_outputs,)


@pytest.mark.parametrize("observation_shape", [(4,), (2, 5)])
@pytest.mark.parametrize("make_estimator, num_outputs", ESTIMATORS)
def test_batch_matches_per_observation_outputs(
    make_estimator, num_outputs, observation_shape
):
    torch.manual_seed(0)
    estimator = make_estimator(observation_shape)
    batch = torch.randn(8, *observation_shape)

    out = estimator(batch)

    assert out.shape == (8, num_outputs)
    expected = torch.stack([estimator(observation) for observation in batch])
    torch.testing.assert_close(out, expected)


def test_unequal_hidden_widths_are_rejected():
    with pytest.raises(ValueError, match="in_features"):
        NNValueEstimatorMultilayer(
            (4,), num_hidden_layers=2, in_features=32, out_features=16
        )
