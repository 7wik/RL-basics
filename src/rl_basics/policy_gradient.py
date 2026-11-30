"""Step 8 - Policy gradient (REINFORCE): learn the policy directly.

Every method so far learned VALUES and acted greedily on them. Here a network
outputs the policy itself, pi(a|s; theta), and we push up the probability of
actions that led to high return:

    theta <- theta + lr * G_t * grad log pi(A_t | S_t; theta)

In PyTorch you write the loss and let autograd take the gradient:

    loss = -(log_probs * returns).mean()       # minus: optimizers minimize

The pieces you'll build:
    1. PolicyNetwork      - MLP: obs -> one logit per action. Sample an action with
                            torch.distributions.Categorical(logits=...)
    2. discounted_returns - G_t for every step of one episode (you did this
                            backwards in Monte Carlo: G = r + gamma * G)
    3. reinforce          - play an episode, compute G_t, one gradient step, repeat

Baseline: subtracting something that doesn't depend on the action (e.g. the mean
return) leaves the gradient unbiased but cuts its variance a lot:

    loss = -(log_probs * (returns - baseline)).mean()

Try baseline=False vs True and compare the learning curves. (Why can't the
baseline depend on the action?)

Why this matters for LLMs: an LLM is a policy (state = prompt + tokens so far,
action = next token). GRPO is this update with a group-average baseline, plus
PPO-style clipping and a KL penalty to a reference model.

Milestone: average return > 400 on CartPole-v1.
Reading: Sutton & Barto ch. 13 (13.1-13.4).
Test:    uv run pytest tests/test_policy_gradient.py
"""

import numpy as np  # noqa: F401
import torch  # noqa: F401
import torch.nn as nn


class PolicyNetwork(nn.Module):
    """obs_dim -> hidden -> n_actions logits (no softmax: Categorical takes logits)."""

    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 128):
        super().__init__()
        raise NotImplementedError

    def forward(self, x):
        raise NotImplementedError


def discounted_returns(rewards, gamma: float) -> np.ndarray:
    """[r_1, ..., r_T] -> [G_0, ..., G_{T-1}] with G_t = r_{t+1} + gamma * G_{t+1}."""
    raise NotImplementedError


def reinforce(env, n_episodes=1000, gamma=0.99, lr=1e-3, baseline=True, seed=0):
    """One gradient step per episode. Returns (policy, episode_returns).

    If baseline=True, subtract the episode's mean return from G_t before the update.
    """
    raise NotImplementedError
