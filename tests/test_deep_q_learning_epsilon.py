import gymnasium as gym
import pytest

torch = pytest.importorskip("torch")

from gridmind.algorithms import DeepQLearning  # noqa: E402

NUM_CALLS = 200


def _algorithm(**kwargs):
    return DeepQLearning(env=gym.make("CartPole-v1"), write_summary=False, **kwargs)


def _count_random_actions(algorithm, monkeypatch):
    """Call _select_action NUM_CALLS times; return how many picked a random action."""
    random_calls = []
    action_space = algorithm.env.action_space
    monkeypatch.setattr(
        action_space, "sample", lambda *a, **k: random_calls.append(1) or 0
    )

    observation, _ = algorithm.env.reset(seed=0)
    observation = algorithm._preprocess(observation)
    torch.manual_seed(0)
    for _ in range(NUM_CALLS):
        algorithm._select_action(observation)
    return len(random_calls)


# With decay off, the fixed epsilon is the one passed in.


def test_greedy_when_fixed_epsilon_is_zero(monkeypatch):
    algorithm = _algorithm(epsilon_decay=False, epsilon=0.0)

    assert _count_random_actions(algorithm, monkeypatch) == 0


def test_random_when_fixed_epsilon_is_one(monkeypatch):
    algorithm = _algorithm(epsilon_decay=False, epsilon=1.0)

    assert _count_random_actions(algorithm, monkeypatch) == NUM_CALLS


def test_uses_an_intermediate_fixed_epsilon(monkeypatch):
    # The old code hard-coded 0.1 (about 20 of 200); 0.5 gives about 100.
    algorithm = _algorithm(epsilon_decay=False, epsilon=0.5)

    assert 70 <= _count_random_actions(algorithm, monkeypatch) <= 130


# With decay on, the schedule (epsilon_max down to epsilon_min) decides.


def test_decay_schedule_ignores_fixed_epsilon(monkeypatch):
    algorithm = _algorithm(
        epsilon_decay=True, epsilon=0.0, epsilon_max=1.0, epsilon_min=1.0
    )

    assert _count_random_actions(algorithm, monkeypatch) == NUM_CALLS


def test_decay_schedule_reaches_epsilon_min(monkeypatch):
    # epsilon_max - rate * step hits epsilon_min = 0 on the first call.
    algorithm = _algorithm(
        epsilon_decay=True,
        epsilon_max=1.0,
        epsilon_min=0.0,
        epsilon_decay_rate=1.0,
    )

    assert _count_random_actions(algorithm, monkeypatch) == 0


# Invalid settings are rejected.


@pytest.mark.parametrize("epsilon", [1.5, -0.1])
def test_rejects_invalid_fixed_epsilon(epsilon):
    with pytest.raises(AssertionError):
        _algorithm(epsilon_decay=False, epsilon=epsilon)


@pytest.mark.parametrize(
    "epsilon_min, epsilon_max",
    [
        (0.5, 0.2),  # floor above the start
        (-0.1, 1.0),
        (0.1, 1.5),
    ],
)
def test_rejects_invalid_decay_schedule(epsilon_min, epsilon_max):
    with pytest.raises(AssertionError):
        _algorithm(epsilon_decay=True, epsilon_min=epsilon_min, epsilon_max=epsilon_max)


def test_accepts_a_constant_decay_schedule():
    _algorithm(epsilon_decay=True, epsilon_min=0.2, epsilon_max=0.2)


# The epsilon attribute shows the value the agent will act with.


def test_epsilon_attribute_starts_at_epsilon_max_with_decay():
    algorithm = _algorithm(epsilon_decay=True, epsilon=0.1, epsilon_max=1.0)

    assert algorithm.epsilon == pytest.approx(1.0)


def test_epsilon_attribute_is_the_fixed_value_without_decay():
    algorithm = _algorithm(epsilon_decay=False, epsilon=0.3)

    assert algorithm.epsilon == pytest.approx(0.3)
