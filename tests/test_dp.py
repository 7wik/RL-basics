import gymnasium as gym
import numpy as np
import pytest

from rl_basics import dp

# FrozenLake 4x4, deterministic. Optimal path from start is 6 steps; reward 1 at goal.
GAMMA = 0.9


@pytest.fixture
def lake():
    env = gym.make("FrozenLake-v1", is_slippery=False)
    return env.unwrapped.P, env.observation_space.n, env.action_space.n


def test_lookahead_terminal_has_no_future(lake, todo):
    P, nS, nA = lake
    V = np.ones(nS) * 100  # if you bootstrap from terminal states, this leaks in
    q = todo(dp.one_step_lookahead, P, V, 14, nA, GAMMA)
    assert np.isclose(q[2], 1.0)  # state 14, RIGHT -> goal (15), reward 1, terminated


def test_value_iteration_optimal(lake, todo):
    P, nS, nA = lake
    policy, V, _ = todo(dp.value_iteration, P, nS, nA, GAMMA)
    assert np.isclose(V[0], GAMMA**5, atol=1e-6)
    assert np.allclose(policy.sum(axis=1), 1.0)


def test_policy_iteration_matches_value_iteration(lake, todo):
    P, nS, nA = lake
    _, V_pi, _ = todo(dp.policy_iteration, P, nS, nA, GAMMA)
    _, V_vi, _ = todo(dp.value_iteration, P, nS, nA, GAMMA)
    assert np.allclose(V_pi, V_vi, atol=1e-5)


def test_dp_on_your_gridworld(todo):
    from rl_basics.envs.gridworld import GridWorld
    env = todo(GridWorld)
    _, V, _ = todo(dp.value_iteration, env.P, 16, 4, 1.0)
    assert np.isclose(V[0], -6.0)
