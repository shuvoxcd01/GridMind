import torch

from gridmind.value_estimators.state_value_estimators.cnn_value_estimator import (
    CNNValueEstimator,
)

OBSERVATION_SHAPE_HWC = (84, 84, 4)


def test_cnn_value_estimator_batch_values():
    estimator = CNNValueEstimator(OBSERVATION_SHAPE_HWC)
    states = torch.rand(3, *OBSERVATION_SHAPE_HWC)

    values = estimator(states)

    assert values.shape == (3, 1)


def test_cnn_value_estimator_single_state_value():
    estimator = CNNValueEstimator(OBSERVATION_SHAPE_HWC)
    state = torch.rand(*OBSERVATION_SHAPE_HWC)

    value = estimator(state)

    assert value.shape == (1,)
    torch.testing.assert_close(value, estimator(state.unsqueeze(0))[0])


def test_cnn_value_estimator_handles_non_square_rgb_frames():
    estimator = CNNValueEstimator((80, 120, 3))

    values = estimator(torch.rand(2, 80, 120, 3))

    assert values.shape == (2, 1)
