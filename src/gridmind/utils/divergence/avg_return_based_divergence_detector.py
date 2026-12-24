from typing import Optional

from gridmind.utils.divergence.base_divergence_detector import BaseDivergenceDetector
from gridmind.utils.performance_evaluation.basic_performance_evaluator import (
    BasicPerformanceEvaluator,
)


class AvgReturnBasedDivergenceDetector(BaseDivergenceDetector):
    """Flags divergence when the average return drops sharply between checks.

    A check diverges when the new average return falls below the previous one
    by more than ``(1 - divergence_threshold) * |previous|``. For positive
    returns that is the same as falling below ``previous * divergence_threshold``;
    the absolute value keeps it correct for negative returns too.

    Because the drop is relative to ``|previous|``, the check gets very
    sensitive when the previous return is close to zero (e.g. sparse-reward
    tasks early in training). Use ``skip_steps`` or ``skip_below_return`` to
    avoid stopping on noise there.

    Args:
        skip_steps: Number of initial checks to skip.
        skip_below_return: Skip the check when the new average return is below
            this value. ``None`` (default) never skips.
        divergence_threshold: Fraction of ``|previous|`` that may be kept;
            0.5 means a drop of more than half counts as divergence.
    """

    def __init__(
        self,
        performance_evaluator: BasicPerformanceEvaluator,
        skip_steps: int = 0,
        skip_below_return: Optional[float] = None,
        divergence_threshold: float = 0.5,
        stop_on_divergence: bool = True,
    ):
        super().__init__(stop_on_divergence=stop_on_divergence)
        self.performance_evaluator = performance_evaluator
        self.current_avg_return = None
        self.prev_avg_return = None
        self.step = 0
        self.skip_steps = skip_steps
        self.skip_below_return = skip_below_return
        self.divergence_threshold = divergence_threshold

    def detect_divergence(self):
        self.step += 1

        if self.step <= self.skip_steps:
            return False

        self.prev_avg_return = self.current_avg_return
        performance_result = self.performance_evaluator.evaluate_performance()
        avg_return = performance_result["Avg Episode Return"]
        self.current_avg_return = avg_return

        if self.prev_avg_return is None:
            return False

        if self.skip_below_return is not None and avg_return < self.skip_below_return:
            return False

        allowed_drop = abs(self.prev_avg_return) * (1 - self.divergence_threshold)
        return avg_return < self.prev_avg_return - allowed_drop
