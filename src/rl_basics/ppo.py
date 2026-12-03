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
    w1 = rng.standard_normal((obs_dim, hidden))/np.sqrt(obs_dim)
    w2 = rng.standard_normal((hidden, ))/np.sqrt(hidden)
    b1 = np.zeros((hidden, ))
    b2 = np.zeros((1,))
    return {"W1": w1, "W2": w2, "b1": b1, "b2": b2}


def critic_forward(critic: dict, X: np.ndarray):
    """X (B, obs_dim) -> (v (B,), h (B, hidden))."""
    h = np.maximum(X @ critic["W1"] + critic["b1"], 0)
    out = h @ critic["W2"] + critic["b2"]
    return out, h



def critic_backward(critic: dict, h: np.ndarray, X: np.ndarray, dv: np.ndarray) -> dict:
    """Gradient of sum_i dv[i] * v_i for every parameter (same keys and shapes as critic).
    Like policy_backward, plus the two biases."""
    # dv -> B,
    # h -> B, hidden
    dw2 =  h.T @ dv # hidden x 1
    db2 = dv.sum(axis=0)
    dh = np.outer(dv, critic["W2"]) # (b,) x (h,) -> (b, h)
    dh[h<=0] = 0
    dw1 = np.dot(X.T, dh)
    db1 = dh.sum(axis=0)
    return {"W1": dw1, "W2": dw2, "b1": db1, "b2": db2}


def compute_gae(rewards, values, next_values, terminateds, dones, gamma=0.99, lam=0.95):
    """GAE over one rollout (numpy arrays, all length T). Returns (advantages, returns).

    values[t] = V(s_t);  next_values[t] = V(s_{t+1}), the real next observation.
    returns = advantages + values.
    """

    # delta_t = r_t + gamma * V(s_{t+1}) * (1 - terminated_t) - V(s_t)     (TD error)
    # A_t     = delta_t + gamma * lam * (1 - done_t) * A_{t+1}             (computed backwards)
    
    T = len(rewards)
    adv = np.zeros((T))
    gae = 0
    for i in reversed(range(T)):
        delta = rewards[i] + gamma*next_values[i]*(1-terminateds[i]) - values[i]
        gae = delta + gamma*lam*(1-dones[i])*gae
        adv[i] = gae
    return adv, adv+values


def clipped_objective(new_logp: np.ndarray, old_logp: np.ndarray, advantages: np.ndarray,
                      clip_eps: float = 0.2):
    """Returns (L_clip, dL_dnew_logp): the mean clipped objective (to MAXIMIZE) and its
    gradient with respect to each new_logp[i] (already including the 1/N of the mean)."""
    N = len(new_logp)
    ratio = np.exp(new_logp - old_logp)
    part1 = ratio*advantages
    part2 = (np.clip(ratio, 1-clip_eps, 1+clip_eps))*advantages
    unclipped = part1 <= part2
    grad = unclipped * ratio * advantages/N
    L_clip = np.minimum(part1, part2).mean()
    return L_clip, grad






def train_ppo(env, total_steps=100_000, n_steps=2048, n_epochs=10, minibatch_size=64,
              gamma=0.99, lam=0.95, clip_eps=0.2, actor_lr=3e-4, critic_lr=1e-3,
              hidden=64, seed=0):
    """Train PPO. Returns (actor, critic, episode_returns), one return per finished episode.

    rng = np.random.default_rng(seed) for init, action sampling and minibatch shuffling;
    env.reset(seed=seed) at the start and env.reset(seed=seed + episode) after each episode.
    """
    rng = np.random.default_rng(seed)
    obs_dim = env.observation_space.shape[0]
    actor = init_model(obs_dim, hidden, rng)
    critic = init_critic(obs_dim, hidden, rng)
    adam_actor = Adam(actor, lr=actor_lr)
    adam_critic = Adam(critic, lr=critic_lr)

    s, _ = env.reset(seed=seed)
    episode, ep_return = 0, 0.0
    episode_returns = []

    for update in range(total_steps // n_steps):
        # ---- 1. collect n_steps transitions with the current policy ----
        obs, actions, old_logp, rewards, next_obs, terms, dones = [], [], [], [], [], [], []
        for _ in range(n_steps):
            p, _ = policy_forward(actor, s)
            a = 1 if rng.random() < p else 0
            s2, r, terminated, truncated, _ = env.step(a)

            obs.append(s)
            actions.append(a)
            old_logp.append(np.log(p) if a == 1 else np.log(1 - p))
            rewards.append(r)
            next_obs.append(s2)            # real next obs, even on truncation
            terms.append(float(terminated))
            dones.append(float(terminated or truncated))

            ep_return += r
            if terminated or truncated:
                episode_returns.append(ep_return)
                episode += 1
                ep_return = 0.0
                s, _ = env.reset(seed=seed + episode)
            else:
                s = s2

        obs, next_obs = np.array(obs), np.array(next_obs)
        actions, old_logp = np.array(actions), np.array(old_logp)
        rewards, terms, dones = np.array(rewards), np.array(terms), np.array(dones)

        # ---- 2. advantages and critic targets ----
        values = critic_forward(critic, obs)[0]
        next_values = critic_forward(critic, next_obs)[0]
        adv, returns = compute_gae(rewards, values, next_values, terms, dones, gamma, lam)

        # ---- 3. several epochs of minibatch updates on this rollout ----
        for epoch in range(n_epochs):
            idx = rng.permutation(n_steps)
            for start in range(0, n_steps, minibatch_size):
                mb = idx[start:start + minibatch_size]
                X, a = obs[mb], actions[mb]
                A = (adv[mb] - adv[mb].mean()) / (adv[mb].std() + 1e-8)

                # actor: maximize the clipped objective
                p, h = policy_forward(actor, X)
                new_logp = np.where(a == 1, np.log(p), np.log(1 - p))
                _, dL_dlogp = clipped_objective(new_logp, old_logp[mb], A, clip_eps)
                dlogit = dL_dlogp * (a - p)
                g = policy_backward(actor, h, X, dlogit)
                adam_actor.step(actor, {k: -v for k, v in g.items()})

                # critic: minimize mean((V - returns)^2)
                v, hc = critic_forward(critic, X)
                dv = 2 * (v - returns[mb]) / len(mb)
                adam_critic.step(critic, critic_backward(critic, hc, X, dv))

    return actor, critic, episode_returns
