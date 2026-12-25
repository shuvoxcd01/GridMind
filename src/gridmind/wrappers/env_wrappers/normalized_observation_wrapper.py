from gridmind.wrappers.env_wrappers.base_gym_wrapper import (
    BaseGymWrapper,
    resolve_finite_bounds,
)


class NormalizedObservationWrapper(BaseGymWrapper):
    """Scales observations to [0, 1] using the observation space's bounds.

    ``low`` and ``high`` (scalars or arrays) override those bounds, and are
    required when the space has infinite bounds (e.g. CartPole's velocities).
    Observations are not clipped: values outside the bounds map outside [0, 1].
    """

    def __init__(self, env, low=None, high=None):
        super().__init__(env)

        self.observation_space_low, self.observation_space_high = resolve_finite_bounds(
            self.env.observation_space, low, high
        )

    def normalize_observation(self, observation):
        normalized_observation = (observation - self.observation_space_low) / (
            self.observation_space_high - self.observation_space_low
        )

        return normalized_observation

    def reset(self, *, seed=None, options=None):
        observation, info = self.env.reset(seed=seed, options=options)
        normalized_observation = self.normalize_observation(observation)

        return normalized_observation, info

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        normalized_observation = self.normalize_observation(observation)

        return normalized_observation, reward, terminated, truncated, info
