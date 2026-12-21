"""What _training_wrapper does when the divergence detector fires."""

from types import SimpleNamespace

from gridmind.algorithms.base_learning_algorithm import BaseLearningAlgorithm
from gridmind.utils.divergence.base_divergence_detector import BaseDivergenceDetector


class PolicyAlgorithm(BaseLearningAlgorithm):
    """Records each epoch; its policy grows by one entry per epoch trained."""

    def __init__(self):
        # _report_all_metrics reads env.spec when divergence is detected.
        env = SimpleNamespace(spec=None)
        super().__init__("PolicyAlgorithm", env=env, write_summary=False)
        self.epochs = []
        self.policy = []

    def _train_episodes(self, num_episodes, prediction_only, *args, **kwargs):
        self.epochs.append(num_episodes)
        self.policy.append(len(self.epochs))

    def _train_steps(self, num_steps, prediction_only, *args, **kwargs):
        raise NotImplementedError

    def _get_policy(self):
        return self.policy

    def set_policy(self, policy, **kwargs):
        self.policy = policy

    def _get_state_value_fn(self, force_functional_interface=True):
        return None

    def _get_state_action_value_fn(self, force_functional_interface=True):
        return None


class CannotSetPolicy(PolicyAlgorithm):
    def set_policy(self, policy, **kwargs):
        raise NotImplementedError


class CannotGetPolicy(PolicyAlgorithm):
    def _get_policy(self):
        raise NotImplementedError


class DivergesAtEpoch(BaseDivergenceDetector):
    def __init__(self, epoch, stop_on_divergence=True):
        super().__init__(stop_on_divergence=stop_on_divergence)
        self.epoch = epoch
        self.calls = 0

    def detect_divergence(self, *args, **kwargs):
        self.calls += 1
        return self.calls >= self.epoch


def _train(algorithm, detector, num_episodes=10):
    algorithm.register_divergence_detector(detector)
    algorithm.train_episodes(num_episodes, prediction_only=False, save_policy=False)


def test_policy_from_before_the_diverged_epoch_is_restored():
    algorithm = PolicyAlgorithm()
    _train(algorithm, DivergesAtEpoch(3))
    # Default interval for 10 episodes is 1, so each epoch is one episode.
    assert algorithm.epochs == [1, 1, 1]
    assert algorithm.policy == [1, 2]


def test_stops_without_crashing_when_set_policy_is_not_implemented(caplog):
    algorithm = CannotSetPolicy()
    _train(algorithm, DivergesAtEpoch(3))
    assert algorithm.epochs == [1, 1, 1]
    assert algorithm.policy == [1, 2, 3]
    assert "cannot restore its policy" in caplog.text


def test_stops_without_crashing_when_policy_cannot_be_cloned(caplog):
    algorithm = CannotGetPolicy()
    _train(algorithm, DivergesAtEpoch(3))
    assert algorithm.epochs == [1, 1, 1]
    assert "cannot restore its policy" in caplog.text


def test_keeps_training_when_not_asked_to_stop():
    algorithm = PolicyAlgorithm()
    _train(algorithm, DivergesAtEpoch(3, stop_on_divergence=False))
    assert algorithm.epochs == [1] * 10
    assert algorithm.policy == list(range(1, 11))
