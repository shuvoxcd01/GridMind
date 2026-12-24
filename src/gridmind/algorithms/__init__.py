"""Public algorithm classes, for example ``from gridmind.algorithms import QLearningTabular``.

The classes are imported lazily, on first access (PEP 562), so that using the
tabular algorithms does not require torch: only the function approximation and
evolutionary algorithms import it.

Tabular:

- ``QLearningTabular``: :class:`~gridmind.algorithms.tabular.temporal_difference.control.q_learning.QLearning`
- ``SarsaTabular``: :class:`~gridmind.algorithms.tabular.temporal_difference.control.sarsa.SARSA`
- ``NStepSARSATabular``: :class:`~gridmind.algorithms.tabular.n_step.control.n_step_sarsa.NStepSARSA`
- ``MCOffPolicyTabular``: :class:`~gridmind.algorithms.tabular.monte_carlo.monte_carlo_off_policy.MonteCarloOffPolicy`
- ``MCESTabular`` (also ``MCES``): :class:`~gridmind.algorithms.tabular.monte_carlo.monte_carlo_exploring_start.MonteCarloES`

Function approximation (need torch):

- ``ProximalPolicyOptimization`` (also ``PPO``): :class:`~gridmind.algorithms.function_approximation.ppo.ppo.PPO`
- ``ActorCritic`` (also ``OneStepActorCritic``): :class:`~gridmind.algorithms.function_approximation.actor_critic.one_step_actor_critic.OneStepActorCritic`
- ``SARSA`` (also ``SemiGradientSARSA``, ``EpisodicSemiGradientSARSA``): :class:`~gridmind.algorithms.function_approximation.temporal_difference.control.episodic_semi_gradient_sarsa.EpisodicSemiGradientSARSA`
- ``DQL`` (also ``DeepQLearning``): :class:`~gridmind.algorithms.function_approximation.temporal_difference.control.deep_q_learning.DeepQLearning`
- ``Reinforce``: :class:`~gridmind.algorithms.function_approximation.monte_carlo.control.reinforce.Reinforce`
- ``ReinforceWithBaseline``: :class:`~gridmind.algorithms.function_approximation.monte_carlo.control.reinforce_with_baseline.ReinforceWithBaseline`

Evolutionary (needs torch):

- ``NeuroEvolution``: :class:`~gridmind.algorithms.evolutionary_rl.neuroevolution.neuroevolution.NeuroEvolution`
"""

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    # For type checkers and IDEs; never runs. Names that are not in __all__
    # are still public (re-exported), hence the noqa: F401 markers.
    from gridmind.algorithms.function_approximation.ppo.ppo import (
        PPO,  # noqa: F401
        PPO as ProximalPolicyOptimization,
    )
    from gridmind.algorithms.function_approximation.actor_critic.one_step_actor_critic import (
        OneStepActorCritic,  # noqa: F401
        OneStepActorCritic as ActorCritic,
    )
    from gridmind.algorithms.function_approximation.temporal_difference.control.deep_q_learning import (
        DeepQLearning,  # noqa: F401
        DeepQLearning as DQL,
    )
    from gridmind.algorithms.function_approximation.temporal_difference.control.episodic_semi_gradient_sarsa import (
        EpisodicSemiGradientSARSA,  # noqa: F401
        EpisodicSemiGradientSARSA as SARSA,
        EpisodicSemiGradientSARSA as SemiGradientSARSA,  # noqa: F401
    )
    from gridmind.algorithms.function_approximation.monte_carlo.control.reinforce import (
        Reinforce,
    )
    from gridmind.algorithms.function_approximation.monte_carlo.control.reinforce_with_baseline import (
        ReinforceWithBaseline,
    )
    from gridmind.algorithms.tabular.temporal_difference.control.q_learning import (
        QLearning as QLearningTabular,
    )
    from gridmind.algorithms.tabular.temporal_difference.control.sarsa import (
        SARSA as SarsaTabular,
    )
    from gridmind.algorithms.tabular.n_step.control.n_step_sarsa import (
        NStepSARSA as NStepSARSATabular,
    )
    from gridmind.algorithms.tabular.monte_carlo.monte_carlo_off_policy import (
        MonteCarloOffPolicy as MCOffPolicyTabular,
    )
    from gridmind.algorithms.tabular.monte_carlo.monte_carlo_exploring_start import (
        MonteCarloES as MCES,  # noqa: F401
        MonteCarloES as MCESTabular,
    )
    from gridmind.algorithms.evolutionary_rl.neuroevolution.neuroevolution import (
        NeuroEvolution,
    )

_FA = "gridmind.algorithms.function_approximation"
_TABULAR = "gridmind.algorithms.tabular"

# Public name -> (module, class name in that module).
_LAZY = {
    # Function approximation-based algorithms (need torch)
    "PPO": (f"{_FA}.ppo.ppo", "PPO"),
    "OneStepActorCritic": (
        f"{_FA}.actor_critic.one_step_actor_critic",
        "OneStepActorCritic",
    ),
    "DeepQLearning": (
        f"{_FA}.temporal_difference.control.deep_q_learning",
        "DeepQLearning",
    ),
    "EpisodicSemiGradientSARSA": (
        f"{_FA}.temporal_difference.control.episodic_semi_gradient_sarsa",
        "EpisodicSemiGradientSARSA",
    ),
    "Reinforce": (f"{_FA}.monte_carlo.control.reinforce", "Reinforce"),
    "ReinforceWithBaseline": (
        f"{_FA}.monte_carlo.control.reinforce_with_baseline",
        "ReinforceWithBaseline",
    ),
    # Tabular algorithms
    "QLearningTabular": (
        f"{_TABULAR}.temporal_difference.control.q_learning",
        "QLearning",
    ),
    "SarsaTabular": (f"{_TABULAR}.temporal_difference.control.sarsa", "SARSA"),
    "NStepSARSATabular": (f"{_TABULAR}.n_step.control.n_step_sarsa", "NStepSARSA"),
    "MCOffPolicyTabular": (
        f"{_TABULAR}.monte_carlo.monte_carlo_off_policy",
        "MonteCarloOffPolicy",
    ),
    "MCES": (f"{_TABULAR}.monte_carlo.monte_carlo_exploring_start", "MonteCarloES"),
    # Evolutionary algorithms (need torch)
    "NeuroEvolution": (
        "gridmind.algorithms.evolutionary_rl.neuroevolution.neuroevolution",
        "NeuroEvolution",
    ),
}

# Aliases
_LAZY["ProximalPolicyOptimization"] = _LAZY["PPO"]
_LAZY["ActorCritic"] = _LAZY["OneStepActorCritic"]
_LAZY["SARSA"] = _LAZY["SemiGradientSARSA"] = _LAZY["EpisodicSemiGradientSARSA"]
_LAZY["DQL"] = _LAZY["DeepQLearning"]
_LAZY["MCESTabular"] = _LAZY["MCES"]


def __getattr__(name):
    try:
        module_name, attr = _LAZY[name]
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None
    value = getattr(import_module(module_name), attr)
    globals()[name] = value  # cache, so __getattr__ runs once per name
    return value


def __dir__():
    return sorted(set(globals()) | set(_LAZY))


# Expose to external users of gridmind.algorithms
__all__ = [
    "ProximalPolicyOptimization",
    "ActorCritic",
    "SARSA",
    "DQL",
    "Reinforce",
    "ReinforceWithBaseline",
    "QLearningTabular",
    "SarsaTabular",
    "NStepSARSATabular",
    "MCOffPolicyTabular",
    "MCESTabular",
    "NeuroEvolution",
]
