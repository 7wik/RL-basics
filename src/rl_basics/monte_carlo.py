"""Step 4 - Monte Carlo: learn from COMPLETE episodes, with no model.

Play an episode to the end, compute the real return
    G_t = r_{t+1} + gamma r_{t+2} + gamma^2 r_{t+3} + ...
for each visited state (or state-action pair), and average those returns.

Tip: states may be tuples (Blackjack-v1 is the classic MC env), so dicts /
collections.defaultdict work better than arrays here.

Reading: Sutton & Barto ch. 5 (5.1-5.4).
Test:    uv run pytest tests/test_monte_carlo.py
"""

from collections import defaultdict  # noqa: F401

import numpy as np  # noqa: F401

from rl_basics.utils import epsilon_greedy  # noqa: F401


def generate_episode(env, policy_fn, seed=None):
    """Run one episode with policy_fn(state) -> action.
    Returns a list of (state, action, reward) tuples."""
    episode = []
    while env.steps < env.max_steps and env.state != env.goal:
        state = env.state
        action = policy_fn(state)
        _, reward, terminated, truncated, _ = env.step(action)
        episode.append((state, action, reward))
        if terminated or truncated:
            break
    return episode

def mc_prediction(env, policy_fn, n_episodes, gamma=1.0, seed=0):
    """First-visit MC prediction of V_pi. Returns a dict state -> value.

    Hint: computing G is easiest walking the episode BACKWARDS.
    """
    episode_returns = defaultdict(list)  # state -> list of returns
    rng = np.random.default_rng(seed)
    for _ in range(n_episodes):
        episode = generate_episode(env, policy_fn, seed=rng.integers(1e9))
        G = 0.0
        visited_states = set()
        for state, action, reward in reversed(episode):
            G = reward + gamma * G
            if state not in visited_states:
                episode_returns[state].append(G)
                visited_states.add(state)
    V = {state: np.mean(returns) for state, returns in episode_returns.items()}
    return V, episode_returns
    


def mc_control(env, n_episodes, gamma=1.0, epsilon=0.1, seed=0):
    """On-policy first-visit MC control with an epsilon-greedy policy.
    Returns (Q, episode_returns), where Q is a dict state -> array of action values
    and episode_returns is a list with the total reward of each episode.

    Why do we need Q(s, a) instead of V(s) when there is no model?
    """
    n_actions = env.action_space.n
    rng = np.random.default_rng(seed)
    Q = defaultdict(lambda: np.zeros(n_actions))
    N = defaultdict(lambda: np.zeros(n_actions))  # visit counts per (s, a)
    episode_returns = []

    state, _ = env.reset(seed=seed)  # seed once; later resets continue the env's RNG
    for i in range(n_episodes):
        if i > 0:
            state, _ = env.reset()

        # Play one episode with the epsilon-greedy policy on the current Q.
        episode = []
        done = False
        while not done:
            action = epsilon_greedy(Q[state], epsilon, rng)
            next_state, reward, terminated, truncated, _ = env.step(action)
            episode.append((state, action, reward))
            state = next_state
            done = terminated or truncated
        episode_returns.append(sum(r for _, _, r in episode))

        # Index of the first visit of each (s, a) pair in this episode.
        first_visit = {}
        for t, (s, a, _) in enumerate(episode):
            first_visit.setdefault((s, a), t)

        # Walk backwards accumulating G; update Q only at first visits.
        G = 0.0
        for t in reversed(range(len(episode))):
            s, a, r = episode[t]
            G = r + gamma * G
            if first_visit[(s, a)] == t:
                N[s][a] += 1
                Q[s][a] += (G - Q[s][a]) / N[s][a]  # incremental mean, as in bandits

    return dict(Q), episode_returns

