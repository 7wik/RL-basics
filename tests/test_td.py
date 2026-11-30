import gymnasium as gym
import numpy as np

from rl_basics import td

CLIFF_START = 36


def cliff():
    return gym.make("CliffWalking-v1")


def greedy_path_length(Q, max_len=100):
    env = cliff()
    s, _ = env.reset(seed=0)
    for t in range(1, max_len + 1):
        s, _, term, _, _ = env.step(int(np.argmax(Q[s])))
        if term:
            return t
    return None


def test_q_learning_finds_optimal_cliff_path(todo):
    Q, _ = todo(td.q_learning, cliff(), 500, seed=0)
    assert greedy_path_length(Q) == 13  # hug the cliff edge


def test_sarsa_finds_safer_path(todo):
    # With constant alpha, a single seed can leave two actions nearly tied in some
    # state and the greedy path loops; so require the safe path on most seeds.
    lengths = [greedy_path_length(todo(td.sarsa, cliff(), 500, seed=s)[0]) for s in range(5)]
    safe = [n for n in lengths if n is not None and n > 13]
    assert len(safe) >= 3, f"greedy path lengths per seed: {lengths}"


def test_sarsa_online_return_beats_q_learning(todo):
    _, r_sarsa = todo(td.sarsa, cliff(), 500, seed=0)
    _, r_q = todo(td.q_learning, cliff(), 500, seed=0)
    assert np.mean(r_sarsa[-100:]) > np.mean(r_q[-100:])


# def test_expected_sarsa_reaches_goal(todo):
#     Q, _ = todo(td.expected_sarsa, cliff(), 500, seed=0)
#     assert greedy_path_length(Q) is not None


def test_double_q_reaches_goal(todo):
    Q, _ = todo(td.double_q_learning, cliff(), 500, seed=0)
    assert greedy_path_length(Q) is not None


# def test_n_step_sarsa_reaches_goal(todo):
#     Q, _ = todo(td.n_step_sarsa, cliff(), 500, n=4, alpha=0.2, seed=0)
#     assert greedy_path_length(Q) is not None


def test_td0_prediction_shape(todo):
    env = gym.make("FrozenLake-v1", is_slippery=False)
    V = todo(td.td0_prediction, env, lambda s: 2, 10)
    assert V.shape == (16,)
