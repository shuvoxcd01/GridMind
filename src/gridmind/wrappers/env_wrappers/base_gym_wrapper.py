import gymnasium
import numpy as np


def resolve_finite_bounds(observation_space, low=None, high=None):
    """Return the (low, high) bounds to scale observations with.

    ``low`` and ``high`` (scalars or arrays) override the observation space's
    bounds. Raises ``ValueError`` if any resulting bound is not finite, since
    scaling by an infinite range silently maps every value to the same point.
    """
    shape = observation_space.shape
    dtype = observation_space.dtype
    if not np.issubdtype(dtype, np.floating):
        dtype = np.float64
    low = np.broadcast_to(observation_space.low if low is None else low, shape).astype(
        dtype
    )
    high = np.broadcast_to(
        observation_space.high if high is None else high, shape
    ).astype(dtype)

    non_finite = np.flatnonzero(~(np.isfinite(low) & np.isfinite(high)))
    if non_finite.size:
        raise ValueError(
            f"Observation dimensions {non_finite.tolist()} have non-finite bounds "
            f"(low={low.tolist()}, high={high.tolist()}). Pass finite `low` and "
            "`high` to the wrapper."
        )
    if np.any(high < low):
        raise ValueError(f"`high` must be >= `low`, got low={low}, high={high}")
    return low, high


class BaseGymWrapper:
    def __init__(self, env: gymnasium.Env):
        self.env = env

    def reset(self, *, seed=None, options=None):
        return self.env.reset(seed=seed, options=options)

    def step(self, action):
        return self.env.step(action)

    def close(self):
        self.env.close()

    def render(self):
        return self.env.render()

    def get_action_space(self):
        return self.env.action_space

    def get_observation_space(self):
        return self.env.observation_space

    def get_reward_range(self):
        return self.env.reward_range

    def get_metadata(self):
        return self.env.metadata

    def get_env(self):
        return self.env

    def __getattr__(self, name):
        return getattr(self.env, name)
