import gymnasium as gym
import numpy as np
import pytest

pytest.importorskip("torch")

from gridmind.algorithms.function_approximation.temporal_difference.control.episodic_semi_gradient_sarsa import (  # noqa: E402
    EpisodicSemiGradientSARSA,
)


def _env():
    return gym.make("FrozenLake-v1", map_name="4x4", is_slippery=False)


def _algorithm(**kwargs):
    return EpisodicSemiGradientSARSA(
        env=_env(), feature_constructor=lambda s: np.eye(16)[s], **kwargs
    )


def _train(algorithm, num_episodes):
    algorithm.train(num_episodes=num_episodes, prediction_only=False, save_policy=False)


def test_uses_the_given_epsilon():
    algorithm = _algorithm(epsilon=0.3)

    assert algorithm.policy.epsilon == pytest.approx(0.3)


def test_keeps_epsilon_fixed_by_default():
    algorithm = _algorithm(epsilon=0.3)

    _train(algorithm, num_episodes=5)

    assert algorithm.policy.epsilon == pytest.approx(0.3)


def test_decays_epsilon_once_per_episode():
    algorithm = _algorithm(epsilon=0.3, epsilon_min=0.05, epsilon_decay=True)

    _train(algorithm, num_episodes=5)

    # The policy's default decay_rate is 0.01 per call.
    assert algorithm.policy.epsilon == pytest.approx(0.25)


def test_decays_epsilon_down_to_epsilon_min():
    algorithm = _algorithm(epsilon=0.1, epsilon_min=0.05, epsilon_decay=True)

    _train(algorithm, num_episodes=20)

    assert algorithm.policy.epsilon == pytest.approx(0.05)


def test_allows_a_greedy_policy_without_decay():
    algorithm = _algorithm(epsilon=0.0)

    assert algorithm.policy.epsilon == 0.0


@pytest.mark.parametrize(
    "epsilon, epsilon_min, epsilon_decay",
    [
        (1.5, 0.01, False),
        (-0.1, 0.01, False),
        # With decay on, epsilon below the floor would be raised to it.
        (0.005, 0.01, True),
    ],
)
def test_rejects_invalid_epsilon(epsilon, epsilon_min, epsilon_decay):
    with pytest.raises(AssertionError):
        _algorithm(
            epsilon=epsilon, epsilon_min=epsilon_min, epsilon_decay=epsilon_decay
        )


# A policy passed in keeps its own epsilon settings.


def test_decays_a_passed_in_policy_that_allows_decay():
    policy = _algorithm(epsilon=0.3, epsilon_min=0.05, epsilon_decay=True).policy
    algorithm = _algorithm(policy=policy)

    _train(algorithm, num_episodes=5)

    assert algorithm.policy.epsilon == pytest.approx(0.25)


def test_does_not_decay_a_passed_in_policy_that_forbids_decay():
    policy = _algorithm(epsilon=0.3, epsilon_decay=False).policy
    algorithm = _algorithm(policy=policy, epsilon_decay=True)

    _train(algorithm, num_episodes=5)

    assert algorithm.policy.epsilon == pytest.approx(0.3)
