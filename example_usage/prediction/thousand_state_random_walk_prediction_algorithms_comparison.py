from gridmind.algorithms.function_approximation.monte_carlo.prediction.gradient_monte_carlo_prediction import (
    GradientMonteCarloPrediction,
)
from gridmind.algorithms.function_approximation.temporal_difference.prediction.semi_gradient_td_0_prediction import (
    SemiGradientTD0Prediction,
)
from gridmind.algorithms.tabular.monte_carlo.prediction.monte_carlo_every_visit_prediction import (
    MonteCarloEveryVisitPrediction,
)
from gridmind.value_estimators.state_value_estimators.nn_value_estimator_linear import (
    NNValueEstimatorLinear,
)
from gridmind.feature_construction.one_hot import OneHotEncoder
from gridmind.feature_construction.state_aggregation import SimpleStateAggregator
from gridmind.policies.random_policy import RandomPolicy
from gridmind.utils.vis_util import plot_state_values
import rl_worlds  # noqa: F401 (registers gymnasium environments)
import gymnasium as gym
import torch


env = gym.make("rl_worlds/ThousandStatesRandomWalk-v0")
policy = RandomPolicy(num_actions=env.action_space.n)
true_value_predictor = MonteCarloEveryVisitPrediction(
    env=env, policy=policy, discount_factor=1.0
)

true_value_predictor.evaluate_policy(num_episodes=10000)
V = true_value_predictor._get_state_value_fn(force_functional_interface=False)

simple_aggregator = SimpleStateAggregator(span=100)
one_hot_feature_constructor = OneHotEncoder(num_classes=10)


def aggregator(s):
    return one_hot_feature_constructor(simple_aggregator(s))


gradient_mc_value_estimator = NNValueEstimatorLinear(observation_shape=(10,))
semi_grad_td_estimator = NNValueEstimatorLinear(observation_shape=(10,))


gradient_mc = GradientMonteCarloPrediction(
    env=env,
    policy=policy,
    step_size=0.001,
    discount_factor=1,
    value_estimator=gradient_mc_value_estimator,
    feature_constructor=aggregator,
)
print(f"NN:\n{gradient_mc.V}")

gradient_mc.evaluate_policy(num_episodes=10000)
gradient_mc_V = gradient_mc.get_state_value_fn(force_functional_interface=False)

semi_gradient_td = SemiGradientTD0Prediction(
    env=env,
    policy=policy,
    discount_factor=1.0,
    step_size=0.22,
    value_estimator=semi_grad_td_estimator,
    feature_constructor=aggregator,
)
semi_gradient_td.evaluate_policy(num_episodes=10000)
semi_gradient_td_V = semi_gradient_td.get_state_value_fn(
    force_functional_interface=False
)

all_states = list(range(1000))
true_values = [V[s] for s in all_states]
gradient_mc_pred_values = [
    gradient_mc_V(torch.tensor(aggregator(s), dtype=torch.float32))
    .squeeze(0)
    .detach()
    .cpu()
    .numpy()
    for s in all_states
]
semi_gradient_td_pred_values = [
    semi_gradient_td_V(torch.tensor(aggregator(s), dtype=torch.float32))
    .squeeze(0)
    .detach()
    .cpu()
    .numpy()
    for s in all_states
]

plot_state_values(
    all_states,
    true_values,
    [gradient_mc_pred_values, semi_gradient_td_pred_values],
)
