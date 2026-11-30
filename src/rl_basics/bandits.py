"""Step 1 - Multi-armed bandits: exploration vs. exploitation.

No states, just k arms. Each agent keeps an estimate Q(a) of every arm's value
and must choose between exploiting the best-looking arm and exploring others.

Reading: Sutton & Barto ch. 2 (2.1-2.7).
Test:    uv run pytest tests/test_bandits.py
Run:     uv run python experiments/01_bandits.py   (once you've written it)

Every agent has the same interface:
    agent.select_action() -> int
    agent.update(action, reward) -> None
"""

import numpy as np

from rl_basics.envs.bandit import BanditTestbed  # noqa: F401
from rl_basics.utils import epsilon_greedy, argmax_random  # noqa: F401


class EpsilonGreedy:
    """Explore uniformly at random with probability epsilon, else exploit.

    Args:
        k: number of arms
        epsilon: exploration rate (0 = pure greedy)
        initial: initial Q estimate for every arm. Try initial=5.0 with
            epsilon=0 later ("optimistic initial values"): why does it explore?
        step_size: None means sample averages (alpha = 1/N(a)); a float means
            a constant alpha.
        seed: for the agent's own RNG

    Key update (the incremental mean, which shows up all over RL):
        Q(a) <- Q(a) + alpha * (reward - Q(a))
    """

    def __init__(self, k, epsilon=0.1, initial=0.0, step_size=None, seed=None):
        # TODO: store params, create self.rng, self.Q (estimates), self.N (counts)
        self.k = k
        self.epsilon = epsilon
        self.initial = initial
        self.step_size = step_size
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.Q = np.full(k, initial)
        self.N = np.zeros(k)

    def select_action(self) -> int:
        """Return an action according to the epsilon-greedy policy."""
        return epsilon_greedy(self.Q, self.epsilon, self.rng)

    def update(self, action: int, reward: float) -> None:
        """Update the agent's estimates of Q(a) and N(a) for the chosen action."""
        self.N[action] += 1
        if self.step_size is None:
            alpha = 1 / self.N[action]
        else:
            alpha = self.step_size
        self.Q[action] += alpha * (reward - self.Q[action])


class UCB:
    """Upper Confidence Bound action selection.

        A_t = argmax_a [ Q(a) + c * sqrt( ln t / N(a) ) ]

    Questions to answer while implementing:
        - What should happen when N(a) == 0?
        - Why does this explore more cleverly than epsilon-greedy?
    """

    def __init__(self, k, c=2.0, seed=None):
        self.c = c
        self.k = k
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.Q = np.zeros(k)
        self.N = np.zeros(k)

    def select_action(self) -> int:
        """Return an action according to the UCB policy."""
        t = self.N.sum() + 1  # current time step (1-indexed)
        ucb_values = np.zeros(self.k)
        for a in range(self.k):
            if self.N[a] == 0:
                ucb_values[a] = np.inf  # ensure each arm is tried at least once
            else:
                ucb_values[a] = self.Q[a] + self.c * np.sqrt(np.log(t) / self.N[a])
        return argmax_random(ucb_values, self.rng)

    def update(self, action: int, reward: float) -> None:
        self.N[action] += 1
        alpha = 1 / self.N[action]
        self.Q[action] += alpha * (reward - self.Q[action])


def run_bandit_experiment(make_agent, n_runs=2000, n_steps=1000, k=10, seed=0):
    """Average an agent's performance over many random bandit problems.

    Args:
        make_agent: function (k, seed) -> a fresh agent
    Returns:
        mean_reward:  array (n_steps,), average reward at each step over runs
        pct_optimal:  array (n_steps,), fraction of runs choosing the optimal arm

    Use BanditTestbed(k, seed=...) for each run (it has .pull(a) and .optimal_action).
    Plotting both curves for a few epsilons reproduces Sutton & Barto fig 2.2.
    """
    reward_array = np.zeros((n_runs, n_steps))
    pct_optimal_array = np.zeros((n_runs, n_steps))
    for run in range(n_runs):
        agent = make_agent(k, seed+run)
        bandit = BanditTestbed(k, seed=seed + run)
        for step in range(n_steps):
            action = agent.select_action()
            reward = bandit.pull(action)
            reward_array[run, step] = reward
            pct_optimal_array[run, step] = int(action == bandit.optimal_action)
            agent.update(action, reward)
    mean_reward = reward_array.mean(axis=0)
    pct_optimal = pct_optimal_array.mean(axis=0)
    return mean_reward, pct_optimal
