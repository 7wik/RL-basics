"""The k-armed bandit testbed (Sutton & Barto, section 2.3).

There are no states here, just k slot machines. Each arm a has a hidden true
value q*(a) ~ N(0, 1), and pulling it pays reward ~ N(q*(a), 1). The agent's
job is to find and exploit the best arm while it is still uncertain.
"""

import numpy as np


class BanditTestbed:
    def __init__(self, k: int = 10, seed: int | None = None):
        self.k = k
        self.rng = np.random.default_rng(seed)
        self.q_star = self.rng.normal(0.0, 1.0, size=k)

    @property
    def optimal_action(self) -> int:
        return int(np.argmax(self.q_star))

    def pull(self, action: int) -> float:
        return float(self.rng.normal(self.q_star[action], 1.0))
