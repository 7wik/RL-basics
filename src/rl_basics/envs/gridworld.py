"""GridWorld: YOUR turn. Implement this environment.

This is the "plumbing" every later algorithm runs on. It follows the same
interface as Gymnasium's toy-text envs (FrozenLake, CliffWalking), so the
algorithms in this repo work on it unchanged.

Run `uv run pytest tests/test_gridworld.py` to check your implementation.
Those tests are skipped while the methods still raise NotImplementedError.

----------------------------------------------------------------------------
Spec (the tests assume these defaults)
----------------------------------------------------------------------------
Layout: an n_rows x n_cols grid. States are integers, numbered row by row:

        state = row * n_cols + col

    Default 4x4:
         0  1  2  3
         4  5  6  7
         8  9 10 11
        12 13 14 15     start = 0 (top-left), goal = 15 (bottom-right)

Actions: 0 = UP, 1 = RIGHT, 2 = DOWN, 3 = LEFT
    Moving into the outer edge leaves the agent where it is.

Rewards: `step_reward` (default -1.0) for EVERY step, including the step
    that enters the goal. So the optimal return from the start of the default
    4x4 grid, with gamma = 1, is -6 (six moves).

Termination: `terminated=True` when the agent reaches the goal.
    `truncated=True` once `max_steps` steps have been taken (default 100),
    so an episode under a bad policy still ends.

Required attributes and methods:
    observation_space : gymnasium.spaces.Discrete(n_rows * n_cols)
    action_space      : gymnasium.spaces.Discrete(4)
    P                 : the model, for dynamic programming (see below)
    reset(seed=None)  -> (state: int, info: dict)
    step(action)      -> (next_state: int, reward: float,
                          terminated: bool, truncated: bool, info: dict)

The model P (same format as Gymnasium's FrozenLake `env.unwrapped.P`):
    P[s][a] = [(prob, next_state, reward, terminated), ...]
    The list holds every possible outcome of taking action a in state s, and
    the probs sum to 1. In a deterministic grid each list has one entry.
    For the goal state (absorbing), every action should map back to the goal
    with reward 0.0 and terminated=True.

Hints:
    - Build P once in __init__ with a helper `_move(state, action) -> next_state`,
      then have step() use the same helper, so the two never disagree.
    - Store an RNG: `self.np_random = np.random.default_rng(seed)` in reset.
      You don't need it while the grid is deterministic, but you will if you
      add stochastic ("slippery") moves later.

Stretch goals once the tests pass:
    - walls / obstacles (a set of blocked states)
    - a "slippery" option: the intended move succeeds with prob 0.8, otherwise
      a perpendicular move happens. P now has several entries per (s, a).
    - a render() method that prints the grid with the agent's position
    - a cliff row like CliffWalking (-100, back to start)
"""

import gymnasium as gym  # noqa: F401  (for gym.spaces.Discrete)
import numpy as np  # noqa: F401

UP, RIGHT, DOWN, LEFT = 0, 1, 2, 3


class GridWorld:
    def __init__(
        self,
        n_rows: int = 4,
        n_cols: int = 4,
        start: int = 0,
        goal: int | None = None,  # None -> bottom-right corner
        step_reward: float = -1.0,
        max_steps: int = 100,
    ):
        self.n_rows = n_rows
        self.n_cols = n_cols
        self.state = self.start = start
        self.goal = goal if goal is not None else n_rows * n_cols - 1
        self.step_reward = step_reward
        self.max_steps = max_steps
        self.steps = 0
        self.observation_space = gym.spaces.Discrete(n_rows * n_cols)
        self.action_space = gym.spaces.Discrete(4)
        self._build_P()  # build the model P[s][a] = [(prob, next_state, reward, terminated), ...]


    def _build_P(self):
        """Build the model P[s][a] = [(prob, next_state, reward, terminated), ...]."""
        self.P = {s: {a: [] for a in range(4)} for s in range(self.n_rows * self.n_cols)}
        for s in range(self.n_rows * self.n_cols):
            for a in range(4):
                if s == self.goal:
                    # absorbing state
                    self.P[s][a] = [(1.0, self.goal, 0.0, True)]
                else:
                    next_state = self._move(s, a)
                    terminated = next_state == self.goal
                    self.P[s][a] = [(1.0, next_state, self.step_reward, terminated)]


    def reset(self, seed: int | None = None):
        self.steps = 0
        self.np_random = np.random.default_rng(seed)
        self.state = self.start
        return self.start, {}

    def _move(self, state: int, action: int) -> int:
        row, col = state // self.n_cols, state % self.n_cols
        if action == UP:
            row = max(0, row - 1)
        elif action == RIGHT:
            col = min(self.n_cols - 1, col + 1)
        elif action == DOWN:
            row = min(self.n_rows - 1, row + 1)
        elif action == LEFT:
            col = max(0, col - 1)
        return row * self.n_cols + col

    def step(self, action: int):
        """Take a step in the environment.
        Return (next_state, reward, terminated, truncated, info).
        """
        # move, compute reward / terminated / truncated, and
        # return (next_state, reward, terminated, truncated, {}).
        self.steps += 1
        next_state = self._move(self.state, action)
        reward = self.step_reward
        terminated = next_state == self.goal
        truncated = self.steps >= self.max_steps
        self.state = next_state
        return next_state, reward, terminated, truncated, {}
