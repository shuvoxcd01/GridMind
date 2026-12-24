import numpy as np
import pytest
import torch

from gridmind.policies.lookup.deterministic_lookup_policy import (
    DeterministicLookupPolicy,
)
from gridmind.policies.parameterized.atari.atari_actor_critic_policy import (
    AtaricActorCriticPolicy,
)
from gridmind.policies.parameterized.atari.atari_policy import AtariPolicy
from gridmind.policies.parameterized.continuous_action_mlp_policy import (
    ContinuousActionMLPPolicy,
)
from gridmind.policies.parameterized.discrete_action_cnn_policy import (
    DiscreteActionCNNPolicy,
)
from gridmind.policies.soft.q_derived.q_table_derived_epsilon_greedy_policy import (
    QTableDerivedEpsilonGreedyPolicy,
)

NUM_ACTIONS = 6
ATARI_SHAPE_CHW = (4, 84, 84)
ATARI_SHAPE_HWC = (84, 84, 4)


# DeterministicLookupPolicy


def test_lookup_policy_returns_one_hot_rows():
    policy = DeterministicLookupPolicy({0: 2, 1: 0}, num_actions=3)

    probs = policy.get_all_action_probabilities([0, 1])

    np.testing.assert_array_equal(probs, [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])


def test_lookup_policy_unknown_state_gives_zero_row():
    policy = DeterministicLookupPolicy({0: 2}, num_actions=3)

    probs = policy.get_all_action_probabilities([0, 7])

    np.testing.assert_array_equal(probs[1], [0.0, 0.0, 0.0])


def test_lookup_policy_accepts_tensor_states():
    policy = DeterministicLookupPolicy({0: 1, 1: 2}, num_actions=3)

    probs = policy.get_all_action_probabilities(torch.tensor([[0], [1]]))

    np.testing.assert_array_equal(probs, [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])


def test_lookup_policy_matches_get_action_prob():
    table = {0: 2, 1: 0, 2: 1}
    policy = DeterministicLookupPolicy(table, num_actions=3)

    probs = policy.get_all_action_probabilities(list(table))

    for i, state in enumerate(table):
        for action in range(3):
            assert probs[i][action] == policy.get_action_prob(state, action)


# AtariPolicy


def test_atari_policy_single_state_probabilities():
    policy = AtariPolicy(ATARI_SHAPE_CHW, NUM_ACTIONS)
    state = torch.randint(0, 256, ATARI_SHAPE_CHW).float()

    probs = policy.get_all_action_probabilities(state)

    assert probs.shape == (1, NUM_ACTIONS)
    torch.testing.assert_close(probs.sum(dim=-1), torch.ones(1))


def test_atari_policy_batch_probabilities():
    policy = AtariPolicy(ATARI_SHAPE_CHW, NUM_ACTIONS)
    states = torch.randint(0, 256, (3, *ATARI_SHAPE_CHW)).float()

    probs = policy.get_all_action_probabilities(states)

    assert probs.shape == (3, NUM_ACTIONS)
    assert torch.all(probs >= 0)
    torch.testing.assert_close(probs.sum(dim=-1), torch.ones(3))


def test_atari_policy_probabilities_are_softmax_of_logits():
    policy = AtariPolicy(ATARI_SHAPE_CHW, NUM_ACTIONS)
    states = torch.randint(0, 256, (2, *ATARI_SHAPE_CHW)).float()

    probs = policy.get_all_action_probabilities(states)

    torch.testing.assert_close(probs, torch.softmax(policy(states), dim=-1))


def test_atari_policy_channel_last_probabilities():
    policy = AtariPolicy(ATARI_SHAPE_HWC, NUM_ACTIONS, channel_first=False)
    states = torch.randint(0, 256, (2, *ATARI_SHAPE_HWC)).float()

    probs = policy.get_all_action_probabilities(states)

    assert probs.shape == (2, NUM_ACTIONS)
    torch.testing.assert_close(probs.sum(dim=-1), torch.ones(2))


def test_atari_actor_critic_policy_can_be_instantiated():
    policy = AtaricActorCriticPolicy(ATARI_SHAPE_CHW, NUM_ACTIONS)
    state = torch.randint(0, 256, ATARI_SHAPE_CHW).float()

    probs = policy.get_all_action_probabilities(state)

    assert probs.shape[-1] == NUM_ACTIONS
    torch.testing.assert_close(probs.sum(), torch.tensor(1.0))


# DiscreteActionCNNPolicy


def test_discrete_cnn_policy_batch_probabilities():
    policy = DiscreteActionCNNPolicy(ATARI_SHAPE_HWC, NUM_ACTIONS)
    states = torch.rand(3, *ATARI_SHAPE_HWC)

    probs = policy.get_all_action_probabilities(states)

    assert probs.shape == (3, NUM_ACTIONS)
    torch.testing.assert_close(probs.sum(dim=-1), torch.ones(3))
    torch.testing.assert_close(probs, torch.softmax(policy(states), dim=-1))


def test_discrete_cnn_policy_single_state_probabilities():
    policy = DiscreteActionCNNPolicy(ATARI_SHAPE_HWC, NUM_ACTIONS)
    state = torch.rand(*ATARI_SHAPE_HWC)

    probs = policy.get_all_action_probabilities(state)

    assert probs.shape == (NUM_ACTIONS,)
    torch.testing.assert_close(probs.sum(), torch.tensor(1.0))


def test_discrete_cnn_policy_single_state_methods_are_consistent():
    policy = DiscreteActionCNNPolicy(ATARI_SHAPE_HWC, NUM_ACTIONS)
    state = torch.rand(*ATARI_SHAPE_HWC)

    probs = policy.get_all_action_probabilities(state)

    for action in range(NUM_ACTIONS):
        prob = policy.get_action_prob(state, action)
        log_prob = policy.get_log_action_prob(state, action)
        assert prob.ndim == 0 and log_prob.ndim == 0
        torch.testing.assert_close(prob, probs[action])
        torch.testing.assert_close(log_prob, torch.log(probs[action]))

    assert policy.get_action(state) in range(NUM_ACTIONS)


# QTableDerivedEpsilonGreedyPolicy


def test_epsilon_greedy_policy_masked_actions_get_zero_probability():
    q_table = {0: np.array([1.0, 2.0, 5.0, 0.0])}
    policy = QTableDerivedEpsilonGreedyPolicy(q_table, num_actions=4, epsilon=0.4)
    action_mask = np.array([1, 1, 0, 0])

    probs = policy.get_all_action_probabilities([0], action_mask=action_mask)

    # Action 2 has the highest Q value but is masked, so action 1 is greedy.
    np.testing.assert_allclose(probs, [0.2, 0.8, 0.0, 0.0])
    assert probs.sum() == pytest.approx(1.0)


def test_epsilon_greedy_policy_unmasked_probabilities():
    q_table = {0: np.array([1.0, 2.0, 5.0, 0.0])}
    policy = QTableDerivedEpsilonGreedyPolicy(q_table, num_actions=4, epsilon=0.4)

    probs = policy.get_all_action_probabilities([0])

    np.testing.assert_allclose(probs, [0.1, 0.1, 0.7, 0.1])


# ContinuousActionMLPPolicy


def test_continuous_policy_can_be_instantiated():
    policy = ContinuousActionMLPPolicy((3,), 1)

    assert isinstance(policy, ContinuousActionMLPPolicy)


def test_continuous_policy_all_action_probabilities_not_implemented():
    policy = ContinuousActionMLPPolicy((3,), 1)

    with pytest.raises(NotImplementedError, match="continuous action space"):
        policy.get_all_action_probabilities(torch.zeros(2, 3))
