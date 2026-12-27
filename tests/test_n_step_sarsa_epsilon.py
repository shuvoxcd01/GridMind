import gymnasium as gym
import pytest

from gridmind.algorithms.tabular.n_step.control.n_step_sarsa import NStepSARSA
from gridmind.algorithms.tabular.n_step.control.n_step_sarsa_snb import (
    NStepSARSASnB,
)


def _env():
    return gym.make("FrozenLake-v1", map_name="4x4", is_slippery=False)


def _train(algorithm, num_episodes):
    algorithm.train(num_episodes=num_episodes, prediction_only=False, save_policy=False)


# NStepSARSA (regular version)


def test_n_step_sarsa_uses_the_given_epsilon():
    algorithm = NStepSARSA(env=_env(), n=2, epsilon=0.3)

    assert algorithm.policy.epsilon == pytest.approx(0.3)


def test_n_step_sarsa_keeps_epsilon_fixed_without_decay():
    algorithm = NStepSARSA(env=_env(), n=2, epsilon=0.3)

    _train(algorithm, num_episodes=5)

    assert algorithm.policy.epsilon == pytest.approx(0.3)


def test_n_step_sarsa_decays_epsilon_once_per_episode():
    algorithm = NStepSARSA(
        env=_env(), n=2, epsilon=0.3, epsilon_min=0.05, epsilon_decay=True
    )

    _train(algorithm, num_episodes=5)

    # The policy's default decay_rate is 0.01 per call.
    assert algorithm.policy.epsilon == pytest.approx(0.25)


def test_n_step_sarsa_decays_epsilon_down_to_epsilon_min():
    algorithm = NStepSARSA(
        env=_env(), n=2, epsilon=0.1, epsilon_min=0.05, epsilon_decay=True
    )

    _train(algorithm, num_episodes=20)

    assert algorithm.policy.epsilon == pytest.approx(0.05)


@pytest.mark.parametrize(
    "epsilon, epsilon_min, epsilon_decay",
    [
        (1.5, 0.001, False),
        (-0.1, 0.001, False),
        (0.1, -0.01, False),
        # Decaying from below the floor makes no sense.
        (0.1, 0.2, True),
    ],
)
def test_n_step_sarsa_rejects_invalid_epsilon(epsilon, epsilon_min, epsilon_decay):
    with pytest.raises(AssertionError):
        NStepSARSA(
            env=_env(),
            n=2,
            epsilon=epsilon,
            epsilon_min=epsilon_min,
            epsilon_decay=epsilon_decay,
        )


def test_n_step_sarsa_allows_a_greedy_policy_without_decay():
    algorithm = NStepSARSA(env=_env(), n=2, epsilon=0.0)

    assert algorithm.policy.epsilon == 0.0


# NStepSARSASnB (book version: fixed epsilon)


def test_n_step_sarsa_snb_uses_the_given_epsilon():
    algorithm = NStepSARSASnB(env=_env(), n=2, epsilon=0.3)

    assert algorithm.policy.epsilon == pytest.approx(0.3)


def test_n_step_sarsa_snb_keeps_epsilon_fixed():
    algorithm = NStepSARSASnB(env=_env(), n=2, epsilon=0.3)

    _train(algorithm, num_episodes=5)

    assert algorithm.policy.epsilon == pytest.approx(0.3)


def test_n_step_sarsa_snb_has_no_epsilon_decay():
    with pytest.raises(TypeError):
        NStepSARSASnB(env=_env(), n=2, epsilon_decay=True)


@pytest.mark.parametrize("epsilon", [1.5, -0.1])
def test_n_step_sarsa_snb_rejects_invalid_epsilon(epsilon):
    with pytest.raises(AssertionError):
        NStepSARSASnB(env=_env(), n=2, epsilon=epsilon)
