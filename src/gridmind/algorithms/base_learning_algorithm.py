from abc import ABC, abstractmethod
import copy
import os
import time
from typing import Callable, Optional
import dill  # nosec B403: used to save and load policies
from gridmind.policies.base_policy import BasePolicy
import logging
from gridmind.config import get_save_dir
from gridmind.utils.divergence.base_divergence_detector import BaseDivergenceDetector
from gridmind.utils.logtools.null_logger import NullWriter
from gridmind.utils.performance_evaluation.base_performance_evaluator import (
    BasePerformanceEvaluator,
)
from gridmind.wrappers.policy_wrappers.preprocessed_observation_policy_wrapper import (
    PreprocessedObservationPolicyWrapper,
)
from gymnasium import Env
from tqdm import tqdm


class BaseLearningAlgorithm(ABC):
    def __init__(
        self,
        name: str,
        env: Optional[Env] = None,
        summary_dir: Optional[str] = None,
        write_summary: bool = False,
    ) -> None:
        self.name = name
        self.logger = logging.getLogger(self.__class__.__name__)

        self.env = env

        if self.env is not None:
            env_name = self.env.spec.id if self.env.spec is not None else "unknown"
        else:
            env_name = "unknown"

        self.epoch_eval_interval = None

        self.perform_evaluation = False
        self.monitor_divergence = False
        self.stop_on_divergence = False

        self.summary_writer = NullWriter()
        self.write_summary = write_summary
        if self.write_summary:
            if summary_dir is None and get_save_dir() is None:
                raise ValueError(
                    "write_summary=True requires either summary_dir or "
                    "gridmind.config.set_save_dir() to be set."
                )
            self._initialize_summary_writer(summary_dir, env_name)

    def _initialize_summary_writer(
        self,
        summary_dir,
        env_name,
        extra_info: str = "",
        use_async_writer: bool = False,
    ):
        from torch.utils.tensorboard import SummaryWriter
        from gridmind.utils.logtools.async_tensorboard_logger import (
            AsyncTensorboardLogger,
        )

        summary_dir = summary_dir if summary_dir is not None else get_save_dir()

        log_dir = os.path.join(
            summary_dir,
            env_name,
            "summaries",
            self.name,
            "run_" + time.strftime("%Y-%m-%d_%H-%M-%S") + extra_info,
        )
        if not os.path.exists(log_dir):
            os.makedirs(log_dir)

        self.summary_writer = (
            SummaryWriter(log_dir=log_dir)
            if not use_async_writer
            else AsyncTensorboardLogger(log_dir=log_dir)
        )

    def register_performance_evaluator(self, evaluator: BasePerformanceEvaluator):
        """Evaluate (and log) the policy after every epoch.

        Meant to be used instead of a divergence detector, not together with
        one: a detector runs its own evaluation, so registering both
        evaluates every epoch twice.
        """
        self.performance_evaluator = evaluator

        if self.performance_evaluator.policy_retriever_fn is None:
            self.performance_evaluator.policy_retriever_fn = self._get_policy

        if self.performance_evaluator.preprocessor_fn is None:
            self.performance_evaluator.preprocessor_fn = self._preprocess

        self.perform_evaluation = True
        self.epoch_eval_interval = evaluator.epoch_eval_interval
        self._warn_if_evaluator_and_detector()

    def register_divergence_detector(self, detector: BaseDivergenceDetector):
        """Check for divergence after every epoch.

        Meant to be used instead of a performance evaluator, not together
        with one: the detector runs its own evaluation, so registering both
        evaluates every epoch twice.
        """
        self.divergence_detector = detector
        self.monitor_divergence = True
        self.stop_on_divergence = detector.stop_on_divergence
        self._warn_if_evaluator_and_detector()

    def _warn_if_evaluator_and_detector(self):
        if self.perform_evaluation and self.monitor_divergence:
            self.logger.warning(
                "Both a performance evaluator and a divergence detector are "
                "registered. They are meant to be used one at a time; with "
                "both, every epoch is evaluated twice."
            )

    def report_policy(self):
        self.logger.info(f" Reporting policy: \n{self._get_policy()}")

    def report_state_values(self):
        return self._get_state_value_fn()

    def report_state_action_values(self):
        return self._get_state_action_value_fn()

    def _preprocess(self, observation):
        return observation

    def speculate_divergence(self):
        if self.current_avg_return is None or self.prev_avg_return is None:
            return False

        return self.current_avg_return < self.prev_avg_return * 0.5

    @abstractmethod
    def _get_state_value_fn(self, force_functional_interface: bool = True):
        raise NotImplementedError("This method must be overridden")

    @abstractmethod
    def _get_state_action_value_fn(self, force_functional_interface: bool = True):
        raise NotImplementedError("This method must be overridden")

    @abstractmethod
    def _get_policy(self):
        raise NotImplementedError("This method must be overridden")

    def get_state_value_fn(
        self, force_functional_interface: bool = True, autopreprocess: bool = False
    ):
        if not autopreprocess:
            return self._get_state_value_fn(
                force_functional_interface=force_functional_interface
            )

        def state_value_fn(s):
            return self._get_state_value_fn(force_functional_interface=True)(
                self._preprocess(s)
            )

        return state_value_fn

    def get_state_action_value_fn(
        self, force_functional_interface: bool = True, autopreprocess: bool = False
    ):
        if not autopreprocess:
            return self._get_state_action_value_fn(
                force_functional_interface=force_functional_interface
            )

        def state_action_value_fn(s, a):
            return self._get_state_action_value_fn(force_functional_interface=True)(
                self._preprocess(s), a
            )

        return state_action_value_fn

    def get_policy(self, autopreprocess: bool = False):
        if not autopreprocess:
            return self._get_policy()

        policy = PreprocessedObservationPolicyWrapper(
            policy=self._get_policy(), preprocess_fn=self._preprocess
        )

        return policy

    @abstractmethod
    def set_policy(self, policy: BasePolicy, **kwargs):
        raise NotImplementedError("This method must be overridden")

    @abstractmethod
    def _train_episodes(
        self, num_episodes: int, prediction_only: bool, *args, **kwargs
    ):
        raise NotImplementedError("This method must be overridden")

    def get_policy_cloned(self):
        policy = self._get_policy()
        cloned_policy = copy.deepcopy(policy)

        return cloned_policy

    def train(
        self,
        num_episodes: Optional[int] = None,
        num_steps: Optional[int] = None,
        prediction_only: bool = False,
        save_policy: bool = True,
        *args,
        **kwargs,
    ):
        if num_episodes is not None and num_steps is not None:
            raise ValueError(
                "Please specify either num_episodes or num_steps, not both."
            )

        if num_episodes is not None:
            return self.train_episodes(
                num_episodes, prediction_only, save_policy, *args, **kwargs
            )

        if num_steps is not None:
            return self.train_steps(
                num_steps, prediction_only, save_policy, *args, **kwargs
            )

        raise ValueError("Please specify either num_episodes or num_steps.")

    def train_steps(
        self,
        num_steps: int,
        prediction_only: bool,
        save_policy: bool = True,
        *args,
        **kwargs,
    ):
        return self._training_wrapper(
            num_steps,
            prediction_only,
            save_policy,
            training_fn=self._train_steps,
            *args,
            **kwargs,
        )

    @abstractmethod
    def _train_steps(self, num_steps: int, prediction_only: bool, *args, **kwargs):
        raise NotImplementedError("This method must be overridden")

    def train_episodes(
        self,
        num_episodes: int,
        prediction_only: bool,
        save_policy: bool = True,
        *args,
        **kwargs,
    ):
        return self._training_wrapper(
            num_episodes,
            prediction_only,
            save_policy,
            training_fn=self._train_episodes,
            *args,
            **kwargs,
        )

    def _epoch_sizes(self, num_iter: int) -> list[int]:
        """Split num_iter episodes (or steps) into training epochs.

        Without an evaluator or divergence detector, training runs as one
        epoch. Otherwise each epoch is epoch_eval_interval long (default:
        a tenth of the run), clamped to [1, num_iter], and any remainder
        becomes a shorter final epoch, so exactly num_iter are trained.
        The default is computed per call and not stored, so it doesn't
        carry over to a later run of a different length.
        """
        if num_iter <= 0:
            return []

        if not (self.perform_evaluation or self.monitor_divergence):
            return [num_iter]

        interval = self.epoch_eval_interval
        if interval is None:
            interval = num_iter // 10
        interval = min(max(interval, 1), num_iter)

        num_full, remainder = divmod(num_iter, interval)
        return [interval] * num_full + ([remainder] if remainder else [])

    def _training_wrapper(
        self,
        num_iter: int,
        prediction_only: bool,
        save_policy: bool,
        training_fn: Callable,
        *args,
        **kwargs,
    ):
        num_trained = 0

        for epoch_size in tqdm(self._epoch_sizes(num_iter)):
            policy_prev = None
            if self.stop_on_divergence:
                try:
                    policy_prev = self.get_policy_cloned()
                except NotImplementedError:
                    pass  # No policy to restore; training still stops on divergence.

            training_fn(epoch_size, prediction_only, *args, **kwargs)
            num_trained += epoch_size

            if self.perform_evaluation:
                performance_evaluation = (
                    self.performance_evaluator.evaluate_performance()
                )
                if performance_evaluation:
                    # Logged against the episodes (or steps) trained so far,
                    # which includes the epoch just finished.
                    if self.write_summary:
                        for key, value in performance_evaluation.items():
                            self.summary_writer.add_scalar(key, value, num_trained)

            if self.monitor_divergence and self.divergence_detector.detect_divergence():
                self.logger.warning("Divergence detected.")
                self._report_all_metrics()
                if self.stop_on_divergence:
                    self.logger.warning("Stopping training due to divergence.")
                    self._restore_policy(policy_prev)
                    break

        if save_policy:
            env_name = self.env.spec.id if self.env.spec is not None else "unknown"

            if get_save_dir() is not None:
                saved_policy_dir = os.path.join(get_save_dir(), env_name)
                self.save_policy(saved_policy_dir)

    def _restore_policy(self, policy_prev):
        """Roll back to the policy from before the diverged epoch, if possible."""
        if policy_prev is not None:
            try:
                self.set_policy(policy_prev)
                self.logger.warning(
                    "Restored the policy from before the diverged epoch."
                )
                return
            except NotImplementedError:
                pass

        self.logger.warning(
            f"{self.name} cannot restore its policy; keeping the diverged one."
        )

    def _report_all_metrics(self):
        try:
            self.report_policy()
        except Exception as e:
            self.logger.error(f"Error while reporting policy: {e}")
        try:
            self.report_state_values()
        except Exception as e:
            self.logger.error(f"Error while reporting state values: {e}")
        try:
            self.report_state_action_values()
        except Exception as e:
            self.logger.error(f"Error while reporting state-action values: {e}")

        env_name = self.env.spec.id if self.env.spec is not None else "unknown"

        if get_save_dir() is not None:
            saved_policy_dir = os.path.join(get_save_dir(), env_name)
            self.save_policy(saved_policy_dir)

    def evaluate_policy(self, num_episodes: int):
        return self._train_episodes(num_episodes, prediction_only=True)

    def optimize_policy(self, num_episodes: int):
        return self.train_episodes(num_episodes, prediction_only=False)

    def save_policy(self, path: str):
        policy = self._get_policy()

        saved_policy_path = os.path.join(path, self.name + "_saved_policy.pkl")

        if not os.path.exists(path):
            os.makedirs(path)

        serialized_policy = dill.dumps(policy)

        with open(saved_policy_path, "wb") as file:
            file.write(serialized_policy)

    @staticmethod
    def load_policy(saved_policy_path: str):
        """Load a policy saved by ``save_policy``.

        This unpickles the file with dill, which can run arbitrary code:
        only load files you trust.
        """
        with open(saved_policy_path, "rb") as file:
            policy = dill.loads(file.read())  # nosec B301: trusted, user-saved file

        return policy
