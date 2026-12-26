"""Slow regression tests: does each algorithm still learn?

Excluded from a plain ``pytest`` run. Run them with::

    pytest tests/regression -m regression --regression-report report/

Every case is trained once per seed and scored on the mean over the seeds:
the error against the exact values for prediction, the return of the learned
policy for control. The thresholds leave room for seed and platform noise, so
a failure means that learning got clearly worse.
"""

import random
from dataclasses import dataclass, field
from typing import Callable

import gymnasium as gym
import numpy as np
import pytest
import torch

from gridmind import algorithms
from gridmind.algorithms.tabular.monte_carlo.prediction.monte_carlo_every_visit_prediction import (
    MonteCarloEveryVisitPrediction,
)
from gridmind.algorithms.tabular.monte_carlo.prediction.monte_carlo_every_visit_prediction_incremental import (
    MonteCarloEveryVisitPredictionIncremental,
)
from gridmind.algorithms.tabular.n_step.prediction.n_step_td_prediction_snb import (
    NStepTDPredictionSnB,
)
from gridmind.algorithms.tabular.temporal_difference.prediction.td_0_prediction import (
    TD0Prediction,
)
from gridmind.policies.random_policy import RandomPolicy

from .envs import GridWorld, RandomWalk

pytestmark = pytest.mark.regression

SEEDS = range(5)


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def environment_name(env):
    """The Gymnasium id, or the class name for the environments in envs.py."""
    return env.spec.id if env.spec else type(env.unwrapped).__name__


# --- Prediction: root mean squared error against the exact values ---

PREDICTION_CASES = {
    "td0": lambda env, policy: TD0Prediction(
        env, policy, step_size=0.02, discount_factor=1.0
    ),
    "n_step_td": lambda env, policy: NStepTDPredictionSnB(
        env, policy, n=3, step_size=0.01, discount_factor=1.0
    ),
    "mc_every_visit": lambda env, policy: MonteCarloEveryVisitPrediction(
        env, policy, discount_factor=1.0
    ),
    "mc_every_visit_incremental": lambda env, policy: (
        MonteCarloEveryVisitPredictionIncremental(
            env, policy, step_size=0.005, discount_factor=1.0
        )
    ),
}


@pytest.mark.parametrize("name", PREDICTION_CASES)
def test_prediction(name, record_case):
    max_error = 0.05
    errors = []
    for seed in SEEDS:
        seed_everything(seed)
        env = RandomWalk()
        env.reset(seed=seed)
        algorithm = PREDICTION_CASES[name](env, RandomPolicy(num_actions=2))
        algorithm.train_episodes(3000, prediction_only=True, save_policy=False)

        value = algorithm.get_state_value_fn()
        squared_errors = [(value(s) - s / 6) ** 2 for s in range(1, 6)]
        errors.append(float(np.sqrt(np.mean(squared_errors))))

    record_case(
        name, environment_name(env), "RMSE", errors, max_error, higher_is_better=False
    )
    assert np.mean(errors) <= max_error


# --- Control: average return of the learned policy ---


def greedy_action(algorithm, observation):
    q_table = algorithm.get_state_action_value_fn(force_functional_interface=False)
    return int(np.argmax(q_table[observation]))


def network_greedy_action(algorithm, observation):
    q_network = algorithm.get_state_action_value_fn()
    with torch.no_grad():
        return int(torch.argmax(q_network(algorithm._preprocess(observation))))


def policy_action(algorithm, observation):
    return algorithm.get_policy(autopreprocess=True).get_action(observation)


@dataclass
class ControlCase:
    make_env: Callable
    make_algorithm: Callable
    train_args: dict
    min_return: float
    select_action: Callable = policy_action
    # Arguments of env.reset(), one evaluation episode each.
    eval_resets: list = field(
        default_factory=lambda: [{"seed": 10_000 + i} for i in range(20)]
    )


def episodes(num_episodes: int):
    return {"num_episodes": num_episodes, "save_policy": False}


def cliff_walking(make_algorithm, num_episodes, min_return):
    return ControlCase(
        make_env=lambda: gym.make("CliffWalking-v0", max_episode_steps=1000),
        make_algorithm=make_algorithm,
        train_args=episodes(num_episodes),
        min_return=min_return,
        select_action=greedy_action,
        eval_resets=[{"seed": 0}],  # deterministic, so one episode is enough
    )


def grid_world(make_algorithm, num_episodes, select_action=greedy_action):
    return ControlCase(
        make_env=lambda: gym.wrappers.TimeLimit(GridWorld(), max_episode_steps=50),
        make_algorithm=make_algorithm,
        train_args=episodes(num_episodes),
        min_return=-2.2,  # optimal: -2
        select_action=select_action,
        eval_resets=[{"options": {"start": s}} for s in range(1, 15)],
    )


def cart_pole(make_algorithm, train_args, min_return):
    # A random policy scores about 22; the maximum is 500.
    return ControlCase(
        make_env=lambda: gym.make("CartPole-v1"),
        make_algorithm=make_algorithm,
        train_args=train_args,
        min_return=min_return,
    )


CONTROL_CASES = {
    # Q-learning finds the shortest path along the cliff (-13); on-policy
    # methods find the safer path (-17).
    "q_learning": cliff_walking(
        lambda env: algorithms.QLearningTabular(
            env, step_size=0.5, discount_factor=1.0
        ),
        num_episodes=500,
        min_return=-14,
    ),
    "sarsa": cliff_walking(
        lambda env: algorithms.SarsaTabular(
            env, step_size=0.5, discount_factor=1.0, epsilon_decay=True
        ),
        num_episodes=1000,
        min_return=-20,
    ),
    "n_step_sarsa": cliff_walking(
        lambda env: algorithms.NStepSARSATabular(
            env, n=4, step_size=0.1, discount_factor=1.0, epsilon_decay=True
        ),
        num_episodes=1000,
        min_return=-21,
    ),
    "mc_exploring_starts": grid_world(
        lambda env: algorithms.MCESTabular(env, discount_factor=1.0),
        num_episodes=3000,
    ),
    "mc_off_policy": grid_world(
        lambda env: algorithms.MCOffPolicyTabular(env, discount_factor=1.0),
        num_episodes=5000,
    ),
    "semi_gradient_sarsa": grid_world(
        lambda env: algorithms.SARSA(
            env,
            step_size=0.1,
            discount_factor=1.0,
            feature_constructor=lambda s: np.eye(16)[s],
        ),
        num_episodes=3000,
        select_action=network_greedy_action,
    ),
    "deep_q_learning": cart_pole(
        lambda env: algorithms.DQL(
            env,
            epsilon_decay_rate=0.0005,
            epsilon_min=0.05,
            replay_buffer_capacity=20_000,
            target_network_update_frequency=500,
        ),
        episodes(200),
        min_return=90,
    ),
    "reinforce": cart_pole(
        lambda env: algorithms.Reinforce(env, step_size=0.0003),
        episodes(1500),
        min_return=60,
    ),
    "reinforce_with_baseline": cart_pole(
        lambda env: algorithms.ReinforceWithBaseline(
            env, policy_step_size=0.0003, value_step_size=0.0003
        ),
        episodes(1000),
        min_return=150,
    ),
    "actor_critic": cart_pole(
        lambda env: algorithms.ActorCritic(
            env, policy_step_size=0.0003, value_step_size=0.001, discount_factor=0.99
        ),
        episodes(1000),
        min_return=40,
    ),
    "ppo": cart_pole(
        lambda env: algorithms.PPO(env, step_size=0.001),
        episodes(60),
        min_return=350,
    ),
    "neuroevolution": cart_pole(
        lambda env: algorithms.NeuroEvolution(env, mutation_std=0.6),
        {"num_generations": 25},
        min_return=350,
    ),
}


def average_return(case, algorithm):
    env = case.make_env()
    returns = []
    for reset_args in case.eval_resets:
        observation, _ = env.reset(**reset_args)
        episode_return, done = 0.0, False
        while not done:
            action = case.select_action(algorithm, observation)
            observation, reward, terminated, truncated, _ = env.step(action)
            episode_return += float(reward)
            done = terminated or truncated
        returns.append(episode_return)
    return float(np.mean(returns))


@pytest.mark.parametrize("name", CONTROL_CASES)
def test_control(name, record_case, save_learning_curves):
    case = CONTROL_CASES[name]
    scores, curves = [], []
    for seed in SEEDS:
        seed_everything(seed)
        env = gym.wrappers.RecordEpisodeStatistics(
            case.make_env(), buffer_length=100_000
        )
        env.reset(seed=seed)
        algorithm = case.make_algorithm(env)
        algorithm.train(**case.train_args)

        curves.append([float(r) for r in env.return_queue])
        scores.append(average_return(case, algorithm))

    environment = environment_name(env)
    save_learning_curves(name, environment, curves)
    record_case(
        name, environment, "return", scores, case.min_return, higher_is_better=True
    )
    assert np.mean(scores) >= case.min_return
