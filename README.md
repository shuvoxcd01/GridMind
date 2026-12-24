# GridMind 🧠

[![CI](https://github.com/shuvoxcd01/GridMind/actions/workflows/ci.yml/badge.svg)](https://github.com/shuvoxcd01/GridMind/actions/workflows/ci.yml)
[![Upload Python Package](https://github.com/shuvoxcd01/GridMind/actions/workflows/python-publish.yml/badge.svg)](https://github.com/shuvoxcd01/GridMind/actions/workflows/python-publish.yml)
[![Documentation Status](https://readthedocs.org/projects/gridmind/badge/?version=latest)](https://gridmind.readthedocs.io/en/latest/)
[![PyPI](https://img.shields.io/pypi/v/gridmind)](https://pypi.org/project/gridmind/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://github.com/shuvoxcd01/GridMind/blob/main/LICENSE)

**GridMind** is a library of reinforcement learning (RL) algorithms. This library prioritizes **tabular implementations** to enhance understanding and facilitate hands-on experimentation with learning patterns in various RL algorithms. GridMind is compatible with **`gymnasium` environments**, making it easy to integrate with a wide range of standard RL environments.

This library is also designed to serve as a companion for readers of the book *Reinforcement Learning: An Introduction (2nd ed.)* by Richard S. Sutton and Andrew G. Barto.

> **Note**: GridMind is a work in progress and will be updated with additional algorithms and features over time.

---
<div align="left">
<table>
<tr>
<td valign="top">

## 📜 Algorithms Included

### Tabular
#### 1. Monte Carlo Methods
   - **Every-Visit MC**: *Prediction*
   - **Exploring Starts**: *Prediction & Control*
   - **Off-Policy MC**: *Prediction & Control*

#### 2. Temporal Difference (TD) Methods
   - **TD(0)**: *Prediction*
   - **SARSA**: *Control*
   - **Q-Learning**: *Control*
   - **Q-Learning with Eligibility Traces**: *Control*

#### 3. N-Step Methods
   - **N-Step TD Prediction**: *Prediction*
   - **N-Step SARSA**: *Control*

### Function Approximation
   - **Semi-gradient TD-0 Prediction**: *Prediction*
   - **Gradient Monte-Carlo Prediction**: *Prediction*
   - **Episodic Semi-gradient SARSA**: *Control*
   - **Deep Q-Learning**: *Control*
   - **REINFORCE**: *Control*
   - **REINFORCE with Baseline**: *Control*
   - **One-Step Actor-Critic**: *Control*
   - **Proximal Policy Optimization (PPO)**: *Control*

### Evolutionary
   - **Neuroevolution**: *Control*

</td>
<td valign="top">
<img src="https://raw.githubusercontent.com/shuvoxcd01/GridMind/main/example_usage/demo.gif" alt="Demo" width="300">

*Figure: GridMind on different environments.*
</td>
</tr>
</table>
</div>

---

## Documentation
[https://gridmind.readthedocs.io/en/latest/](https://gridmind.readthedocs.io/en/latest/)


## Getting Started 🚀

To use GridMind, you’ll need:
- Python (>= 3.10)

1. **Installation**: Install it from **PyPI**:
    ```bash
    pip install "gridmind[all]"
    ```
    Or clone the repository and install it from source:
    ```bash
    git clone https://github.com/shuvoxcd01/GridMind.git
    cd GridMind
    pip install ".[all]"
    ```

    Optional extras:
    - `fun_app`: `torch` and `torchinfo`.
    - `examples`: environments used by the examples (`gymnasium[toy-text]`, `minigrid`, `rl-worlds`), including rendering support.
    - `all`: everything above, plus `gymnasium[box2d]`.

    > **Note**: GridMind currently needs `torch` for every algorithm, including the tabular ones, but `torch` is not yet a core dependency. Install `all`, or at least `fun_app`; a plain `pip install gridmind` will fail on import.

2. **Basic Usage** (rendering needs the `examples` extra, included in `all`):
    ```python
    from gridmind.algorithms import QLearningTabular
    import gymnasium as gym

    # Initialize the Taxi-v3 environment
    env = gym.make("Taxi-v3")
    agent = QLearningTabular(env=env)

    # Train the agent
    agent.train(num_episodes=10000)

    # Get the learned policy
    policy = agent.get_policy()

    # Close and re-open the environment for rendering
    env.close()
    env = gym.make("Taxi-v3", render_mode="human")

    # Demonstrate the policy. Taxi only allows some actions in each state,
    # so pass its action mask (the agent used it during training too).
    obs, info = env.reset()
    for step in range(100):
        action = policy.get_action_deterministic(
            state=obs, action_mask=info["action_mask"]
        )
        next_obs, reward, terminated, truncated, info = env.step(action=action)
        print("Reward: ", reward)
        obs = next_obs
        env.render()

        if terminated or truncated:
            obs, info = env.reset()

    env.close()
    ```


3. **More Examples**: [`example_usage/`](https://github.com/shuvoxcd01/GridMind/tree/main/example_usage) has scripts for many environments (Taxi, FrozenLake, CliffWalking, CartPole, MountainCar, MiniGrid, and more), split into `control/` and `prediction/`. They need the `examples` extra.


## 🌍 Contribution

Contributions are welcome! Whether it’s bug fixes, new features, or suggestions, feel free to open an issue or submit a pull request. We appreciate the community's input in making GridMind a valuable learning resource for all.

To set up a development environment:
```bash
git clone https://github.com/shuvoxcd01/GridMind.git
cd GridMind
pip install -e ".[all]"
pip install pytest pre-commit
pre-commit install

pytest                       # run the tests
pre-commit run --all-files   # run the linters and checks
```


## Citation

If you use GridMind in your work, please cite it. GitHub's **"Cite this repository"** button (in the sidebar of the [repository page](https://github.com/shuvoxcd01/GridMind)) gives APA and BibTeX formats, based on [`CITATION.cff`](https://github.com/shuvoxcd01/GridMind/blob/main/CITATION.cff). Or use this BibTeX entry:

```bibtex
@software{das_gridmind,
  author = {Das, Falguni Shuvo},
  title  = {GridMind: A Reinforcement Learning Algorithms Library},
  url    = {https://github.com/shuvoxcd01/GridMind},
  year   = {2024}
}
```


## License

GridMind is released under the [MIT License](https://github.com/shuvoxcd01/GridMind/blob/main/LICENSE).
