import subprocess  # nosec B404: runs only the current Python interpreter
import sys
import textwrap

import gridmind.algorithms as algorithms

TABULAR = [
    "QLearningTabular",
    "SarsaTabular",
    "NStepSARSATabular",
    "MCOffPolicyTabular",
    "MCESTabular",
]


def _run_without_torch(code: str) -> subprocess.CompletedProcess:
    """Run code in a fresh interpreter in which importing torch fails."""
    blocker = textwrap.dedent(
        """
        import sys

        class _BlockTorch:
            def find_spec(self, name, path=None, target=None):
                if name == "torch" or name.startswith("torch."):
                    raise ImportError("torch is blocked for this test")

        sys.meta_path.insert(0, _BlockTorch())
        """
    )
    return subprocess.run(  # nosec B603: fixed argv, no shell
        [sys.executable, "-c", blocker + textwrap.dedent(code)],
        capture_output=True,
        text=True,
    )


def test_tabular_algorithms_import_and_train_without_torch():
    result = _run_without_torch(
        f"""
        import gymnasium as gym
        from gridmind.algorithms import {", ".join(TABULAR)}

        agent = QLearningTabular(env=gym.make("Taxi-v3"))
        agent.train(num_episodes=2, save_policy=False)
        """
    )
    assert result.returncode == 0, result.stderr


def test_torch_algorithms_still_need_torch():
    result = _run_without_torch("from gridmind.algorithms import PPO")
    assert result.returncode != 0
    assert "torch is blocked" in result.stderr


def test_all_public_names_resolve():
    assert set(algorithms.__all__) <= set(algorithms._LAZY)
    for name in algorithms._LAZY:
        assert isinstance(getattr(algorithms, name), type), name
    assert algorithms.SemiGradientSARSA is algorithms.EpisodicSemiGradientSARSA
    assert algorithms.MCESTabular is algorithms.MCES


def test_unknown_name_raises_attribute_error():
    try:
        algorithms.DoesNotExist
    except AttributeError:
        pass
    else:
        raise AssertionError("expected AttributeError")
