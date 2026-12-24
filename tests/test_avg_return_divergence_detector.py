"""AvgReturnBasedDivergenceDetector decisions for positive and negative returns."""

import math

import pytest

from gridmind.utils.divergence.avg_return_based_divergence_detector import (
    AvgReturnBasedDivergenceDetector,
)


class ScriptedEvaluator:
    """Returns a fixed sequence of average returns, one per evaluation."""

    def __init__(self, returns):
        self.returns = iter(returns)

    def evaluate_performance(self):
        return {"Avg Episode Return": next(self.returns)}


def _second_check(prev, current, **kwargs):
    detector = AvgReturnBasedDivergenceDetector(
        performance_evaluator=ScriptedEvaluator([prev, current]), **kwargs
    )
    assert detector.detect_divergence() is False  # first check has no baseline
    return detector.detect_divergence()


@pytest.mark.parametrize(
    "prev, current, diverged",
    [
        (100.0, 60.0, False),  # kept more than half
        (100.0, 40.0, True),  # lost more than half
        (-100.0, -60.0, False),  # improvement
        (-100.0, -140.0, False),  # worse, but within half of |prev|
        (-100.0, -160.0, True),  # lost more than half of |prev|
    ],
)
def test_drop_is_measured_relative_to_abs_previous_return(prev, current, diverged):
    assert _second_check(prev, current) is diverged


def test_improvement_on_negative_returns_is_not_divergence_even_without_skipping():
    assert _second_check(-100.0, -60.0, skip_below_return=-math.inf) is False


def test_skip_below_return_still_skips_when_set():
    assert _second_check(-100.0, -160.0, skip_below_return=0.0) is False
