import pytest

from gridmind.value_estimators.state_value_estimators.nn_value_estimator_multilayer import (
    NNValueEstimatorMultilayer,
)


def test_unequal_hidden_widths_are_rejected():
    with pytest.raises(ValueError, match="in_features"):
        NNValueEstimatorMultilayer(
            (4,), num_hidden_layers=2, in_features=32, out_features=16
        )
