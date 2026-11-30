"""Step 3 - Dynamic programming: planning when the model is KNOWN.

You get the model P[s][a] = [(prob, next_state, reward, terminated), ...]
(your GridWorld.P, or Gymnasium's `gym.make("FrozenLake-v1").unwrapped.P`).
No interaction with the env is needed; everything comes from the Bellman equations:

    V_pi(s) = sum_a pi(a|s) sum_{s',r} p(s',r|s,a) [ r + gamma V_pi(s') ]   (expectation)
    V*(s)   = max_a        sum_{s',r} p(s',r|s,a) [ r + gamma V*(s')    ]   (optimality)

Convention: a policy is an array of shape (n_states, n_actions) with
policy[s, a] = pi(a|s). A deterministic policy is one-hot per row.

Reading: Sutton & Barto ch. 4 (4.1-4.4).
Test:    uv run pytest tests/test_dp.py
"""

import numpy as np  # noqa: F401


def one_step_lookahead(P, V, s, n_actions, gamma):
    """returns q(s, a) = sum_{s',r} p(s',r|s,a) [ r + gamma V(s') ] for all actions a."""
    q = np.zeros(n_actions)
    for a in range(n_actions):
        for prob, next_state, reward, terminated in P[s][a]:
            if terminated:
                q[a] += prob * reward
            else:
                q[a] += prob * (reward + gamma * V[next_state])
    return q


def policy_evaluation(P, policy, gamma=0.99, theta=1e-8):
    """Iterative policy evaluation: sweep all states, applying the Bellman
    expectation equation, until the largest change in a sweep is < theta.
    Returns V (array of length n_states)."""
    V = np.zeros(len(P))
    while True:
        delta = 0
        for s in range(len(P)):
            v_old = V[s]
            q = one_step_lookahead(P, V, s, len(policy[s]), gamma)
            V[s] = np.sum(policy[s] * q)
            delta = max(delta, abs(V[s] - v_old))
        if delta < theta:
            break
    return V


def policy_improvement(P, V, n_states, n_actions, gamma=0.99):
    """Return the deterministic policy (one-hot rows) that is greedy w.r.t. V."""
    policy = np.zeros((n_states, n_actions))
    for s in range(n_states):
        q = one_step_lookahead(P, V, s, n_actions, gamma)
        best_a = np.argmax(q)
        policy[s, best_a] = 1
    return policy


def policy_iteration(P, n_states, n_actions, gamma=0.99, theta=1e-8):
    """Evaluate -> improve -> repeat until the policy stops changing.
    Returns (policy, V, n_iterations)."""
    policy = np.ones((n_states, n_actions)) / n_actions  # start with uniform random
    n_iterations = 0
    while True:
        V = policy_evaluation(P, policy, gamma, theta)
        new_policy = policy_improvement(P, V, n_states, n_actions, gamma)
        if np.max(np.abs(new_policy - policy)) < theta:  # no change
            break
        policy = new_policy
        n_iterations += 1
    return policy, V, n_iterations


def value_iteration(P, n_states, n_actions, gamma=0.99, theta=1e-8):
    """Sweep V(s) <- max_a q(s, a) until convergence, then extract the greedy policy.
    Returns (policy, V, n_sweeps).

    Compare with policy_iteration: how many sweeps does each need?
    """
    V = np.zeros(n_states)
    n_sweeps = 0
    while True:
        delta = 0
        for s in range(n_states):
            v_old = V[s]
            q = one_step_lookahead(P, V, s, n_actions, gamma)
            V[s] = np.max(q)
            delta = max(delta, abs(V[s] - v_old))
        n_sweeps += 1
        if delta < theta:
            break
    policy = policy_improvement(P, V, n_states, n_actions, gamma)
    return policy, V, n_sweeps