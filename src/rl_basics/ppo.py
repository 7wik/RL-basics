"""Step 9 - PPO (Proximal Policy Optimization) in pure numpy.

Your REINFORCE, plus three upgrades. The ACTOR is exactly your REINFORCE network:
reuse init_model / policy_forward / policy_backward from policy_gradient.py
(they already work on a batch of observations: X of shape (B, obs_dim)).

1. A learned baseline: a CRITIC network V(s), trained by regression on returns.
   The best baseline is the expected return from that state, so learn it.
   Same shape as the actor but with BIASES and no sigmoid:

       h = relu(W1 @ x + b1)        v = W2 @ h + b2

   (Why biases? The upright state is x ~ 0, and its value should be ~100. Without
   biases relu(W1 @ 0) = 0, so V(0) would be stuck at 0.)

2. GAE advantages (Generalized Advantage Estimation) instead of Monte Carlo G_t:

       delta_t = r_t + gamma * V(s_{t+1}) * (1 - terminated_t) - V(s_t)     (TD error)
       A_t     = delta_t + gamma * lam * (1 - done_t) * A_{t+1}             (computed backwards)

   lam = 1 -> A_t = G_t - V(s_t)  (Monte Carlo: unbiased, noisy)
   lam = 0 -> A_t = delta_t       (one-step TD: low noise, biased if V is wrong)
   Because V fills in the rest of the return, a rollout can stop mid-episode:
   PPO collects a fixed number of STEPS per update, not whole episodes.

   terminated vs done (same lesson as DQN):
     terminated_t: s_{t+1} is a real end (pole fell) -> no future value
     done_t = terminated or truncated: the episode ended here, so don't let
              A_{t+1} (from the NEXT episode) leak into A_t
   On truncation (500-step limit) the pole was still up, so you DO bootstrap
   from V(s_{t+1}): next_values must be V of the real final observation, not of
   the reset state.

3. Reuse each rollout for several epochs of minibatches. After the first update
   the policy no longer matches the one that collected the data, so weight each
   sample by the probability ratio

       ratio = pi_new(a|s) / pi_old(a|s) = exp(new_logp - old_logp)

   and clip it so one rollout can't move the policy too far:

       L_clip = mean( min(ratio * A, clip(ratio, 1 - eps, 1 + eps) * A) )      MAXIMIZE

   Gradient: where the min picks the unclipped term, dL/d new_logp = ratio * A / N;
   where it picks the clipped (constant) term, the gradient is 0: that sample has
   had its say for this rollout.

Backprop to the actor's logit (chain rule, you know the last link from REINFORCE):
    d log pi(a|s) / d logit = a - p      ->  d L / d logit = dL/dnew_logp * (a - p)
Then policy_backward(actor, h, X, that) gives the gradients. Ascent: hand Adam the
NEGATIVE gradient, since Adam minimizes.

Critic loss: mean((V(s) - returns)^2), returns = advantages + values (from GAE).
    d loss / d v_i = 2 (v_i - returns_i) / N   ->  critic_backward(...)

Optimizer: Adam from optim.py (write it once, used here and in dqn_np.py).
PPO is fragile with plain SGD.

Shape of train_ppo:

    for each update (total_steps // n_steps of them):
        collect n_steps transitions: obs, action, old log pi(a|s) (store it NOW),
            reward, V(s), V(s'), terminated, done   (reset the env when done)
        advantages, returns = compute_gae(...)
        for epoch in range(n_epochs):
            for each shuffled minibatch of indices:
                standardize the minibatch advantages
                actor: forward, new_logp, clipped_objective, backward, Adam step
                critic: forward, MSE gradient, critic_backward, Adam step

Why this matters for LLMs: this IS the RLHF algorithm (InstructGPT). State =
prompt + tokens so far, action = next token, reward from a reward model at the
end, plus a KL penalty to a reference model. GRPO = this objective with the
critic replaced by the mean reward of a group of answers to the same prompt.

Milestone: return 500 on CartPole-v1 within ~100k steps (~5 s).
Reading: Schulman et al. 2017, "Proximal Policy Optimization Algorithms" (arXiv 1707.06347);
         "The 37 Implementation Details of PPO" (ICLR blog track, 2022) when debugging.
Test:    uv run pytest tests/test_ppo.py
"""

import numpy as np

from rl_basics.optim import Adam  # noqa: F401
from rl_basics.policy_gradient import init_model, policy_backward, policy_forward  # noqa: F401  (the actor)


def init_critic(obs_dim: int, hidden: int, rng: np.random.Generator) -> dict:
    """{"W1": (hidden, obs_dim), "b1": (hidden,), "W2": (hidden,), "b2": (1,)}.
    Weights Gaussian scaled by 1/sqrt(fan_in), biases zero."""
    raise NotImplementedError


def critic_forward(critic: dict, X: np.ndarray):
    """X (B, obs_dim) -> (v (B,), h (B, hidden))."""
    raise NotImplementedError


def critic_backward(critic: dict, h: np.ndarray, X: np.ndarray, dv: np.ndarray) -> dict:
    """Gradient of sum_i dv[i] * v_i for every parameter (same keys and shapes as critic).
    Like policy_backward, plus the two biases."""
    raise NotImplementedError


def compute_gae(rewards, values, next_values, terminateds, dones, gamma=0.99, lam=0.95):
    """GAE over one rollout (numpy arrays, all length T). Returns (advantages, returns).

    values[t] = V(s_t);  next_values[t] = V(s_{t+1}), the real next observation.
    returns = advantages + values.
    """
    raise NotImplementedError


def clipped_objective(new_logp: np.ndarray, old_logp: np.ndarray, advantages: np.ndarray,
                      clip_eps: float = 0.2):
    """Returns (L_clip, dL_dnew_logp): the mean clipped objective (to MAXIMIZE) and its
    gradient with respect to each new_logp[i] (already including the 1/N of the mean)."""
    raise NotImplementedError


def train_ppo(env, total_steps=100_000, n_steps=2048, n_epochs=10, minibatch_size=64,
              gamma=0.99, lam=0.95, clip_eps=0.2, actor_lr=3e-4, critic_lr=1e-3,
              hidden=64, seed=0):
    """Train PPO. Returns (actor, critic, episode_returns), one return per finished episode.

    rng = np.random.default_rng(seed) for init, action sampling and minibatch shuffling;
    env.reset(seed=seed) at the start and env.reset(seed=seed + episode) after each episode.
    """
    raise NotImplementedError
