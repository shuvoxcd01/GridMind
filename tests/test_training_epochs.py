"""How _training_wrapper splits a run into epochs, and the steps it logs."""

import pytest

from gridmind.algorithms.base_learning_algorithm import BaseLearningAlgorithm
from gridmind.utils.divergence.base_divergence_detector import BaseDivergenceDetector
from gridmind.utils.performance_evaluation.base_performance_evaluator import (
    BasePerformanceEvaluator,
)


class CountingAlgorithm(BaseLearningAlgorithm):
    """Records the size of each epoch it is asked to train."""

    def __init__(self):
        super().__init__("CountingAlgorithm", env=None, write_summary=False)
        self.epochs = []

    def _train_episodes(self, num_episodes, prediction_only, *args, **kwargs):
        self.epochs.append(num_episodes)

    def _train_steps(self, num_steps, prediction_only, *args, **kwargs):
        self.epochs.append(num_steps)

    def _get_policy(self):
        return None

    def set_policy(self, policy, **kwargs):
        pass

    def _get_state_value_fn(self, force_functional_interface=True):
        return None

    def _get_state_action_value_fn(self, force_functional_interface=True):
        return None


class ConstantEvaluator(BasePerformanceEvaluator):
    def __init__(self, epoch_eval_interval=None):
        super().__init__(
            env=None,
            policy_retriever_fn=lambda: None,
            preprocessor_fn=lambda x: x,
            epoch_eval_interval=epoch_eval_interval,
        )

    def evaluate_performance(self, *args, **kwargs):
        return {"return": 1.0}


class CountingEvaluator(ConstantEvaluator):
    def __init__(self, epoch_eval_interval=None):
        super().__init__(epoch_eval_interval)
        self.calls = 0

    def evaluate_performance(self, *args, **kwargs):
        self.calls += 1
        return super().evaluate_performance()


class NeverDivergesDetector(BaseDivergenceDetector):
    def __init__(self):
        # stop_on_divergence=False: restoring the policy is a separate issue (C7).
        super().__init__(stop_on_divergence=False)
        self.calls = 0

    def detect_divergence(self, *args, **kwargs):
        self.calls += 1
        return False


class RecordingWriter:
    def __init__(self):
        self.steps = []

    def add_scalar(self, tag, value, step):
        self.steps.append(step)


def _make(epoch_eval_interval=None, evaluate=True):
    algorithm = CountingAlgorithm()
    if evaluate:
        algorithm.register_performance_evaluator(ConstantEvaluator(epoch_eval_interval))
    return algorithm


def _train(algorithm, num_episodes):
    algorithm.train_episodes(num_episodes, prediction_only=False, save_policy=False)


def test_without_evaluator_trains_in_one_epoch():
    algorithm = _make(evaluate=False)
    _train(algorithm, 25)
    assert algorithm.epochs == [25]


def test_short_run_with_default_interval_trains_every_episode():
    # The default interval, num_iter // 10, is 0 here; it must not divide by 0.
    algorithm = _make()
    _train(algorithm, 5)
    assert algorithm.epochs == [1] * 5


def test_interval_longer_than_run_still_trains():
    algorithm = _make(epoch_eval_interval=100)
    _train(algorithm, 50)
    assert algorithm.epochs == [50]


@pytest.mark.parametrize(
    "num_episodes, interval, expected",
    [
        (25, None, [2] * 12 + [1]),
        (1999, 1000, [1000, 999]),
        (100, 10, [10] * 10),
    ],
)
def test_remainder_is_trained(num_episodes, interval, expected):
    algorithm = _make(epoch_eval_interval=interval)
    _train(algorithm, num_episodes)
    assert algorithm.epochs == expected
    assert sum(algorithm.epochs) == num_episodes


def test_default_interval_does_not_carry_over_to_next_run():
    algorithm = _make()
    _train(algorithm, 1000)
    algorithm.epochs.clear()
    _train(algorithm, 50)
    assert algorithm.epochs == [5] * 10


def test_steps_are_split_the_same_way():
    algorithm = _make(epoch_eval_interval=40)
    algorithm.train_steps(100, prediction_only=False, save_policy=False)
    assert algorithm.epochs == [40, 40, 20]


def test_summary_step_counts_the_epoch_just_trained():
    algorithm = _make(epoch_eval_interval=10)
    algorithm.write_summary = True
    algorithm.summary_writer = RecordingWriter()
    _train(algorithm, 25)
    assert algorithm.summary_writer.steps == [10, 20, 25]


def test_zero_iterations_trains_nothing():
    algorithm = _make()
    _train(algorithm, 0)
    assert algorithm.epochs == []


@pytest.mark.parametrize("interval", [0, -5])
def test_non_positive_interval_is_clamped_to_one(interval):
    algorithm = _make(epoch_eval_interval=interval)
    _train(algorithm, 3)
    assert algorithm.epochs == [1, 1, 1]


def test_interval_equal_to_run_is_one_epoch():
    algorithm = _make(epoch_eval_interval=30)
    _train(algorithm, 30)
    assert algorithm.epochs == [30]


def test_default_interval_is_not_stored_on_the_algorithm():
    algorithm = _make()
    _train(algorithm, 100)
    assert algorithm.epoch_eval_interval is None


def test_evaluator_runs_once_after_each_epoch():
    algorithm = CountingAlgorithm()
    evaluator = CountingEvaluator(epoch_eval_interval=10)
    algorithm.register_performance_evaluator(evaluator)
    _train(algorithm, 25)
    assert evaluator.calls == len(algorithm.epochs) == 3


class ProgressRecordingEvaluator(ConstantEvaluator):
    def __init__(self, epoch_eval_interval=None):
        super().__init__(epoch_eval_interval)
        self.num_trained = []

    def evaluate_performance(self, *args, **kwargs):
        self.num_trained.append(kwargs.get("num_trained"))
        return super().evaluate_performance()


def test_evaluator_is_told_how_much_has_been_trained():
    algorithm = CountingAlgorithm()
    evaluator = ProgressRecordingEvaluator(epoch_eval_interval=10)
    algorithm.register_performance_evaluator(evaluator)
    _train(algorithm, 25)
    # Includes the epoch just finished, like the TensorBoard step.
    assert evaluator.num_trained == [10, 20, 25]


def test_divergence_detector_alone_also_splits_into_epochs():
    algorithm = CountingAlgorithm()
    detector = NeverDivergesDetector()
    algorithm.register_divergence_detector(detector)
    _train(algorithm, 25)
    # No evaluator, so the default interval applies: 25 // 10 = 2.
    assert algorithm.epochs == [2] * 12 + [1]
    assert detector.calls == 13


@pytest.mark.parametrize("evaluator_first", [True, False])
def test_registering_evaluator_and_detector_together_warns(caplog, evaluator_first):
    algorithm = CountingAlgorithm()
    register = [
        lambda: algorithm.register_performance_evaluator(CountingEvaluator()),
        lambda: algorithm.register_divergence_detector(NeverDivergesDetector()),
    ]
    if not evaluator_first:
        register.reverse()

    register[0]()
    assert "meant to be used one at a time" not in caplog.text

    register[1]()
    assert "meant to be used one at a time" in caplog.text
