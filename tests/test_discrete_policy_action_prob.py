"""get_action_prob must pick an action (last dimension), never a state (batch dimension)."""

import pytest
import torch

from gridmind.policies.parameterized.actor_critic_policy import ActorCriticPolicy
from gridmind.policies.parameterized.atari.atari_policy import AtariPolicy
from gridmind.policies.parameterized.discrete_action_mlp_policy import (
    DiscreteActionMLPPolicy,
)

NUM_ACTIONS = 4
BATCH_SIZE = 5


def _atari():
    shape = (4, 84, 84)
    policy = AtariPolicy(shape, NUM_ACTIONS)
    return policy, shape, policy.forward, lambda s: torch.randint(0, 256, s).float()


def _actor_critic():
    shape = (6,)
    policy = ActorCriticPolicy(shape, NUM_ACTIONS)
    return policy, shape, policy.actor, torch.randn


def _discrete_mlp():
    shape = (6,)
    policy = DiscreteActionMLPPolicy(shape, NUM_ACTIONS, num_hidden_layers=2)
    return policy, shape, policy.forward, torch.randn


# Each factory returns (policy, observation shape, logits function, state sampler).
POLICIES = [
    pytest.param(_atari, id="atari"),
    pytest.param(_actor_critic, id="actor_critic"),
    pytest.param(_discrete_mlp, id="discrete_mlp"),
]


@pytest.fixture(params=POLICIES)
def setup(request):
    torch.manual_seed(0)
    return request.param()


@pytest.mark.parametrize("action", range(NUM_ACTIONS))
def test_single_state_action_prob_is_a_scalar(setup, action):
    policy, shape, logits_fn, sample = setup
    state = sample(shape)

    with torch.no_grad():
        expected = torch.softmax(logits_fn(state), dim=-1).reshape(-1)[action]
        prob = policy.get_action_prob(state, action)

    assert prob.shape == ()
    torch.testing.assert_close(prob, expected)


@pytest.mark.parametrize("action", range(NUM_ACTIONS))
def test_batch_action_prob_has_one_entry_per_state(setup, action):
    policy, shape, logits_fn, sample = setup
    states = sample((BATCH_SIZE, *shape))

    with torch.no_grad():
        expected = torch.softmax(logits_fn(states), dim=-1)[:, action]
        probs = policy.get_action_prob(states, action)

    assert probs.shape == (BATCH_SIZE,)
    torch.testing.assert_close(probs, expected)


@pytest.mark.parametrize("action", range(NUM_ACTIONS))
def test_discrete_mlp_log_action_prob_matches_log_of_prob(action):
    torch.manual_seed(0)
    policy = DiscreteActionMLPPolicy((6,), NUM_ACTIONS, num_hidden_layers=2)
    states = torch.randn(BATCH_SIZE, 6)

    with torch.no_grad():
        expected = torch.log_softmax(policy(states), dim=-1)[:, action]
        log_probs = policy.get_log_action_prob(states, action)

    assert log_probs.shape == (BATCH_SIZE,)
    torch.testing.assert_close(log_probs, expected)
