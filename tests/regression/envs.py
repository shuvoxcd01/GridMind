"""Small environments whose exact solutions are known."""

import gymnasium as gym


class RandomWalk(gym.Env):
    """Five-state random walk (Sutton & Barto, Example 6.2).

    States 1..5 are non-terminal; 0 and 6 are terminal. Reaching 6 pays 1.
    Under the uniformly random policy with no discounting, V(s) = s / 6.
    """

    observation_space = gym.spaces.Discrete(7)
    action_space = gym.spaces.Discrete(2)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.state = 3
        return self.state, {}

    def step(self, action):
        self.state += 1 if action == 1 else -1
        terminated = self.state in (0, 6)
        return self.state, float(self.state == 6), terminated, False, {}


class GridWorld(gym.Env):
    """4x4 gridworld (Sutton & Barto, Example 4.1) with random start states.

    The corners 0 and 15 are terminal and every step costs 1, so the optimal
    return is minus the distance to the nearer corner: -2 on average over the
    14 start states. Pass options={"start": s} to choose the start state.
    """

    observation_space = gym.spaces.Discrete(16)
    action_space = gym.spaces.Discrete(4)
    moves = [(-1, 0), (0, 1), (1, 0), (0, -1)]

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options is not None and "start" in options:
            self.state = options["start"]
        else:
            self.state = int(self.np_random.integers(1, 15))
        return self.state, {}

    def step(self, action):
        row, col = divmod(self.state, 4)
        d_row, d_col = self.moves[action]
        row = min(max(row + d_row, 0), 3)
        col = min(max(col + d_col, 0), 3)
        self.state = 4 * row + col
        return self.state, -1.0, self.state in (0, 15), False, {}
