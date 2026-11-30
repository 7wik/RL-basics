"""Steps 5 & 6 - Temporal-difference learning: learn from every STEP by bootstrapping.

    V(s) <- V(s) + alpha * (target - V(s))

The control methods differ only in their TARGET:
    SARSA           r + gamma Q(s', a')                      a' = the action actually taken next
    Q-learning      r + gamma max_a Q(s', a)
    Expected SARSA  r + gamma sum_a pi(a|s') Q(s', a)
    Double Q        r + gamma Q2(s', argmax_a Q1(s', a))     (randomly swap roles)
    n-step SARSA    r_1 + ... + gamma^{n-1} r_n + gamma^n Q(s_n, a_n)

Things to get right:
    - `terminated` (a real terminal state)  -> no bootstrap term
    - `truncated`  (a time limit)           -> the state isn't terminal; should you bootstrap?

Use integer states: Q = np.zeros((env.observation_space.n, env.action_space.n)).
Each control function returns (Q, episode_returns).

Headline experiment: CliffWalking-v1 (gymnasium), epsilon = 0.1, alpha = 0.5.
SARSA learns the SAFE path and Q-learning the OPTIMAL (cliff-edge) path, but
Q-learning gets a LOWER online return. Explain why. (Sutton & Barto, example 6.6.)

Reading: Sutton & Barto ch. 6 (6.1-6.7), ch. 7 (7.1-7.2).
Test:    uv run pytest tests/test_td.py
"""

import numpy as np  # noqa: F401

from rl_basics.utils import epsilon_greedy, epsilon_greedy_probs  # noqa: F401


def td0_prediction(env, policy_fn, n_episodes, alpha=0.1, gamma=1.0, seed=0):
    """TD(0) estimate of V_pi. Returns an array of length n_states."""
    V = np.zeros(env.observation_space.n)
    rng = np.random.default_rng(seed)
    for _ in range(n_episodes):
        state, _ = env.reset(seed=int(rng.integers(1e9)))
        done = False
        while not done:
            action = policy_fn(state)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            if terminated:
                target = reward
            else:
                target = reward + gamma * V[next_state]
            V[state] += alpha * (target - V[state])
            state = next_state
    return V


def sarsa(env, n_episodes, alpha=0.5, gamma=1.0, epsilon=0.1, seed=0):
    Q = np.zeros((env.observation_space.n, env.action_space.n))
    rng = np.random.default_rng(seed)
    episode_returns = [] 
    for _ in range(n_episodes):
        state, _ = env.reset(seed=int(rng.integers(1e9)))
        action = epsilon_greedy(Q[state], epsilon, rng)
        done = False
        total = 0.0
        while not done:
            next_state, reward, terminated, truncated, _ = env.step(action)
            next_action = epsilon_greedy(Q[next_state], epsilon, rng)
            done = terminated or truncated
            total += reward
            if terminated:
                target = reward
            else:
                target = reward + gamma * Q[next_state, next_action]
            Q[state, action] += alpha * (target - Q[state, action])
            state, action = next_state, next_action
        episode_returns.append(total)
    return Q, episode_returns


def q_learning(env, n_episodes, alpha=0.5, gamma=1.0, epsilon=0.1, seed=0):
    Q = np.zeros((env.observation_space.n, env.action_space.n))
    rng = np.random.default_rng(seed)
    episode_returns = []
    for _ in range(n_episodes):
        state, _ = env.reset(seed=int(rng.integers(1e9)))
        done = False
        total = 0.0
        while not done:
            action = epsilon_greedy(Q[state], epsilon, rng)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total += reward
            if terminated:
                target = reward
            else:
                target = reward + gamma * np.max(Q[next_state])
            Q[state, action] += alpha * (target - Q[state, action])
            state = next_state
        episode_returns.append(total)
    return Q, episode_returns


def expected_sarsa(env, n_episodes, alpha=0.5, gamma=1.0, epsilon=0.1, seed=0):
    raise NotImplementedError


def double_q_learning(env, n_episodes, alpha=0.5, gamma=1.0, epsilon=0.1, seed=0):
    """Keep two tables. Act on Q1 + Q2. Each step, flip a coin to pick which
    table to update; that table selects the argmax, the other one evaluates it.
    Return (Q1 + Q2) / 2 as Q."""
    Q1 = np.zeros((env.observation_space.n, env.action_space.n))
    Q2 = np.zeros((env.observation_space.n, env.action_space.n))
    rng = np.random.default_rng(seed)
    episode_returns = []
    for _ in range(n_episodes):
        state, _ = env.reset(seed=int(rng.integers(int(1e9))))
        done = False
        total = 0.0
        while not done:
            action = epsilon_greedy(Q1[state] + Q2[state], epsilon, rng)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            total += reward
            if rng.random() < 0.5:
                # update Q1
                if terminated:
                    target = reward
                else:
                    best_next_action = np.argmax(Q1[next_state])
                    target = reward + gamma * Q2[next_state, best_next_action]
                Q1[state, action] += alpha * (target - Q1[state, action])
            else:
                # update Q2
                if terminated:
                    target = reward
                else:
                    best_next_action = np.argmax(Q2[next_state])
                    target = reward + gamma * Q1[next_state, best_next_action]
                Q2[state, action] += alpha * (target - Q2[state, action])
            state = next_state
        episode_returns.append(total)
    return (Q1 + Q2) / 2, episode_returns
def n_step_sarsa(env, n_episodes, n=4, alpha=0.5, gamma=1.0, epsilon=0.1, seed=0):
    """Sutton & Barto pseudocode, section 7.2. The index bookkeeping (t, tau, T)
    is the tricky part: trace a 3-step episode with n=2 on paper first."""
    raise NotImplementedError
