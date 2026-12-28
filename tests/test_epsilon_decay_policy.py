import pytest

from gridmind.policies.soft.q_derived.q_table_derived_epsilon_greedy_policy import (
    QTableDerivedEpsilonGreedyPolicy,
)


def _table_policy(**kwargs):
    return QTableDerivedEpsilonGreedyPolicy(q_table={}, num_actions=2, **kwargs)


def _network_policy(**kwargs):
    torch = pytest.importorskip("torch")
    from gridmind.policies.soft.q_derived.q_network_derived_epsilon_greedy_policy import (
        QNetworkDerivedEpsilonGreedyPolicy,
    )

    return QNetworkDerivedEpsilonGreedyPolicy(
        q_network=torch.nn.Linear(1, 2), num_actions=2, **kwargs
    )


POLICIES = [
    pytest.param(_table_policy, id="q-table"),
    pytest.param(_network_policy, id="q-network"),
]


@pytest.mark.parametrize("make_policy", POLICIES)
@pytest.mark.parametrize(
    "epsilon, decay_rate, epsilon_min",
    [
        # The defaults: 0.1 - 9 * 0.01 is just above 0.001, then one more
        # step would go below it.
        (0.1, 0.01, 0.001),
        (1.0, 0.01, 0.05),
        # A single step already overshoots the floor.
        (0.1, 0.03, 0.05),
    ],
)
def test_decay_epsilon_reaches_epsilon_min(
    make_policy, epsilon, decay_rate, epsilon_min
):
    policy = make_policy(
        epsilon=epsilon,
        decay_rate=decay_rate,
        epsilon_min=epsilon_min,
        allow_decay=True,
    )

    for _ in range(200):
        policy.decay_epsilon()

    assert policy.epsilon == pytest.approx(epsilon_min)


@pytest.mark.parametrize("make_policy", POLICIES)
def test_decay_epsilon_subtracts_decay_rate_above_the_floor(make_policy):
    policy = make_policy(
        epsilon=0.5, decay_rate=0.1, epsilon_min=0.05, allow_decay=True
    )

    policy.decay_epsilon()
    policy.decay_epsilon()

    assert policy.epsilon == pytest.approx(0.3)
