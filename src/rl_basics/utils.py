"""Small helpers shared by the tabular algorithms."""

import numpy as np


def argmax_random(values: np.ndarray, rng: np.random.Generator) -> int:
    """argmax that breaks ties uniformly at random.

    np.argmax always returns the *first* max. Early on most Q-values are equal
    (all zeros), so plain argmax would always pick action 0 and bias exploration.
    """
    best = np.flatnonzero(values == values.max())
    return int(rng.choice(best))


def epsilon_greedy(q_values: np.ndarray, epsilon: float, rng: np.random.Generator) -> int:
    """With probability epsilon return a uniformly random action,
    otherwise the greedy action (use argmax_random)."""
    alpha = rng.random()
    if alpha < epsilon:
        action = rng.integers(len(q_values))
    else:
        action = argmax_random(q_values, rng)
    return action


def epsilon_greedy_probs(q_values: np.ndarray, epsilon: float) -> np.ndarray:
    """return the full action distribution pi(.|s) of an epsilon-greedy policy,
    an array of length n_actions that sums to 1. (Needed for Expected SARSA.)
    The greedy action is chosen with probability 1-epsilon, and all other actions
    are chosen uniformly at random with probability epsilon.
    """
    random_action_prob = epsilon * 1.0 / len(q_values)
    mask = (q_values == q_values.max()).astype(np.float64)
    mask /= mask.sum()  # normalize to sum to 1
    greedy_action_prob = (1 - epsilon) * mask
    prob = random_action_prob + greedy_action_prob
    return prob/prob.sum()  # normalize to sum to 1, in case of numerical issues


def moving_average(x, window: int = 50) -> np.ndarray:
    """Smooth a noisy learning curve for plotting."""
    x = np.asarray(x, dtype=float)
    if len(x) < window:
        return x
    return np.convolve(x, np.ones(window) / window, mode="valid")
