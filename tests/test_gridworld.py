import numpy as np
import pytest

from rl_basics.envs.gridworld import DOWN, LEFT, RIGHT, UP, GridWorld


@pytest.fixture
def env(todo):
    return todo(GridWorld)


def test_spaces(env):
    assert env.observation_space.n == 16
    assert env.action_space.n == 4


def test_reset_returns_start(env, todo):
    s, info = todo(env.reset, seed=0)
    assert s == 0 and isinstance(info, dict)


def test_walls_keep_agent_in_place(env, todo):
    todo(env.reset, seed=0)
    s, r, term, trunc, _ = todo(env.step, UP)
    assert (s, r, term, trunc) == (0, -1.0, False, False)
    s, *_ = env.step(LEFT)
    assert s == 0


def test_reaching_goal_terminates(env, todo):
    todo(env.reset, seed=0)
    for a in [RIGHT, RIGHT, RIGHT, DOWN, DOWN]:
        _, _, term, _, _ = todo(env.step, a)
        assert not term
    s, r, term, _, _ = env.step(DOWN)
    assert s == 15 and r == -1.0 and term


def test_truncation(todo):
    env = todo(GridWorld, max_steps=5)
    todo(env.reset)
    for i in range(5):
        _, _, term, trunc, _ = todo(env.step, UP)
    assert trunc and not term


def test_model_matches_step(env, todo):
    for s in range(16):
        for a in range(4):
            outcomes = env.P[s][a]
            assert np.isclose(sum(p for p, *_ in outcomes), 1.0)
    # in the deterministic grid, P must agree with step() from the start state
    for a in range(4):
        todo(env.reset)
        s2, r, term, _, _ = env.step(a)
        (p, ps2, pr, pterm), = env.P[0][a]
        assert (ps2, pr, pterm) == (s2, r, term)


def test_goal_is_absorbing(env):
    for a in range(4):
        for p, s2, r, term in env.P[15][a]:
            assert s2 == 15 and r == 0.0 and term
