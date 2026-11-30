import gymnasium as gym
import numpy as np

from rl_basics.monte_carlo import generate_episode, mc_control, mc_prediction


def test_generate_episode_format(todo):
    env = gym.make("FrozenLake-v1", is_slippery=False)
    ep = todo(generate_episode, env, lambda s: 2, seed=0)  # always RIGHT
    assert all(len(step) == 3 for step in ep)


def test_mc_prediction_deterministic_path(todo):
    # RIGHT x3 then DOWN x3 reaches the goal: every visited state's return is 1 with gamma=1
    env = gym.make("FrozenLake-v1", is_slippery=False)
    plan = {0: 2, 1: 2, 2: 2, 3: 1, 7: 1, 11: 1}
    V = todo(mc_prediction, env, lambda s: plan[s], 5, gamma=1.0)
    assert all(np.isclose(V[s], 1.0) for s in plan)


def test_mc_control_blackjack_improves(todo):
    env = gym.make("Blackjack-v1")
    _, returns = todo(mc_control, env, 50_000, epsilon=0.1, seed=0)
    assert np.mean(returns[-5000:]) > np.mean(returns[:5000])
