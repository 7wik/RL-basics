import numpy as np

from rl_basics.bandits import UCB, EpsilonGreedy, run_bandit_experiment
from rl_basics.utils import epsilon_greedy, epsilon_greedy_probs


def test_epsilon_greedy_probs(todo):
    p = todo(epsilon_greedy_probs, np.array([0.0, 1.0, 0.5]), 0.3)
    assert np.isclose(p.sum(), 1.0)
    assert np.allclose(p, [0.1, 0.8, 0.1])


def test_epsilon_greedy_is_greedy_when_epsilon_zero(todo):
    rng = np.random.default_rng(0)
    q = np.array([0.0, 2.0, 1.0])
    assert all(todo(epsilon_greedy, q, 0.0, rng) == 1 for _ in range(50))


def test_sample_average_update(todo):
    agent = todo(EpsilonGreedy, 3, epsilon=0.0, seed=0)
    for r in [1.0, 2.0, 3.0]:
        todo(agent.update, 0, r)
    assert np.isclose(agent.Q[0], 2.0)  # mean of 1, 2, 3


def test_ucb_tries_every_arm_first(todo):
    agent = todo(UCB, 5, seed=0)
    chosen = set()
    for _ in range(5):
        a = todo(agent.select_action)
        chosen.add(a)
        agent.update(a, 0.0)
    assert chosen == set(range(5))


def test_exploration_beats_greedy(todo):
    def greedy(k, seed): return EpsilonGreedy(k, epsilon=0.0, seed=seed)
    def eps(k, seed): return EpsilonGreedy(k, epsilon=0.1, seed=seed)
    _, opt_greedy = todo(run_bandit_experiment, greedy, n_runs=200, n_steps=500)
    _, opt_eps = todo(run_bandit_experiment, eps, n_runs=200, n_steps=500)
    assert opt_eps[-100:].mean() > opt_greedy[-100:].mean()
