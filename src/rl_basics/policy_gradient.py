"""Step 8 - Policy gradient (REINFORCE) in pure numpy, Karpathy style.

Follows Karpathy, "Deep Reinforcement Learning: Pong from Pixels"
(https://karpathy.github.io/2016/05/31/rl/) and his 130-line pg-pong.py.
Same algorithm, but on CartPole's 4-number state instead of Pong pixels.

Every method so far learned VALUES and acted greedily on them. Here a network
outputs the policy itself and we push up the probability of actions that led
to high return:

    theta <- theta + lr * G_t * grad log pi(A_t | S_t; theta)

No autograd: you write the forward pass, the backward pass and the optimizer.

The policy (2 actions, so one sigmoid output, like Pong's UP/DOWN):

    h = relu(W1 @ x)          W1: (hidden, obs_dim)    no biases, like Karpathy
    p = sigmoid(W2 @ h)       W2: (hidden,)            p = P(action = 1)

Sample a = 1 with probability p. Karpathy's trick: treat the sampled action as
a "fake label" y and compute d log pi(a|x) / d logit. Work out what that is for
a sigmoid output (it's a one-line expression in y and p). Store it every step.

At the end of an episode, multiply each step's d log pi / d logit by that step's
G_t ("modulate the gradient with advantage") and backprop through the network.

The pieces you'll build:
    1. init_model         - random W1, W2 (scale ~ 1/sqrt(fan_in))
    2. policy_forward     - x -> (p, h); keep h, the backward pass needs it
    3. policy_backward    - stacked episode arrays -> gradients for W1, W2
    4. discounted_returns - G_t for every step (G = r + gamma * G, backwards)
    5. reinforce          - the training loop, with batches of episodes and RMSProp

Baseline: standardize the returns of each episode, (G - mean) / std, like
Karpathy. Subtracting something that doesn't depend on the action leaves the
gradient unbiased but cuts its variance. (Why can't it depend on the action?)

RMSProp: per-parameter step = lr * g / (sqrt(cache) + eps) with
cache <- decay * cache + (1 - decay) * g**2. Note the PLUS: we do gradient
ASCENT on expected return.

Why this matters for LLMs: an LLM is a policy (state = prompt + tokens so far,
action = next token). GRPO is this update with a group-average baseline, plus
PPO-style clipping and a KL penalty to a reference model.

Milestone: average return > 400 on CartPole-v1 (the defaults below get there
in ~1000 episodes, a few seconds).
Reading: Sutton & Barto ch. 13 (13.1-13.4), Karpathy's post above.
Test:    uv run pytest tests/test_policy_gradient.py
"""

import numpy as np
from rl_basics.optim import Adam


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def init_model(obs_dim: int, hidden: int, rng: np.random.Generator) -> dict:
    """{"W1": (hidden, obs_dim), "W2": (hidden,)}, Gaussian scaled by 1/sqrt(fan_in)."""
    w1 = rng.standard_normal((hidden, obs_dim))/np.sqrt(obs_dim)
    w2 = rng.standard_normal((hidden, ))/np.sqrt(hidden)
    return {"W1": w1, "W2": w2}
    


def policy_forward(model: dict, x: np.ndarray):
    """One observation x (obs_dim,) -> (p, h).

    p: float, probability of action 1.   h: (hidden,) hidden activations.
    """
    w1, w2 = model["W1"], model["W2"]

    act1 = np.maximum(0, x @ w1.T)
    act2 = act1 @ w2
    output_prob = sigmoid(act2)
    return output_prob, act1



def policy_backward(model: dict, eph: np.ndarray, epx: np.ndarray, epdlogp: np.ndarray) -> dict:
    """Backprop a whole episode at once.

    eph:     (T, hidden)   hidden activations of every step
    epx:     (T, obs_dim)  observations of every step
    epdlogp: (T,)          upstream gradient on each step's logit
                           (d log pi / d logit, already multiplied by G_t)
    Returns {"W1": ..., "W2": ...} with the same shapes as model, the gradient
    of sum_t epdlogp[t] * logit_t. Remember: relu passes no gradient where h <= 0.
    """
    w1, w2 = model["W1"], model["W2"]
    dw2 = np.dot(eph.T, epdlogp)
    dh = np.outer(epdlogp, w2)
    dh[eph <= 0] = 0
    dw1 = np.dot(dh.T, epx)
    return {"W1": dw1, "W2": dw2}




def discounted_returns(rewards, gamma: float) -> np.ndarray:
    """[r_1, ..., r_T] -> [G_0, ..., G_{T-1}] with G_t = r_{t+1} + gamma * G_{t+1}."""
    n = len(rewards)
    discounted_rewards = np.zeros_like(rewards)
    prev = 0
    for i in range(n-1, -1, -1):
        prev = rewards[i] + gamma*prev
        discounted_rewards[i] = prev
    return discounted_rewards



def reinforce(env, n_episodes=1000, gamma=0.99, lr=1e-2, hidden=32, batch_size=10,
              decay_rate=0.99, baseline=True, seed=0):
    """Train a policy with REINFORCE. Returns (model, episode_returns).

    Each episode: play with sampled actions, recording x, h, dlogp and r per step;
    compute G_t (standardized if baseline=True); add policy_backward(...) into a
    gradient buffer. Every batch_size episodes: one RMSProp ascent step, then
    zero the buffer.

    Use rng = np.random.default_rng(seed) for init and action sampling, and
    env.reset(seed=seed + episode) so runs are reproducible.
    """

    rng = np.random.default_rng(seed)
    s, _ = env.reset(seed=seed)
    obs_dim = s.shape[0]
    model = init_model(obs_dim, hidden, rng)
    episode_returns = []
    xs = []
    hs = []
    rs = []
    ps = []
    ys = []
    gs = []
    adam = Adam(model, lr=lr)
    for i in range(n_episodes):
        s, _ = env.reset(seed=seed+i)
        done = False
        r_ = []
        while not done:
            p, output = policy_forward(model, s)
            if rng.random() > p:
                action = 0
            else:
                action = 1
            obs, r, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                done  = True
            xs.append(s)
            hs.append(output)
            r_.append(r)
            ys.append(action)
            ps.append(p)
            s = obs
        rs += r_
        episode_returns.append(np.sum(r_))
        G = discounted_returns(np.array(r_), gamma)
        gs.append(G)
        if (i+1)%batch_size==0:
            G_ = np.concatenate(gs)
            xs = np.array(xs)
            hs = np.array(hs)
            rs = np.array(rs)
            ys = np.array(ys)
            ps = np.array(ps)
            dlogps = ys - ps
            if baseline:
                G_ = (G_ - G_.mean()) / (G_.std() + 1e-8)
            epdlogp = dlogps*G_
            # n_steps = len(epdlogp)
            dw = policy_backward(model, hs, xs, epdlogp)
            # model["W1"] += lr*dw["W1"]/n_steps
            # model["W2"] += lr*dw["W2"]/n_steps
            adam.step(model, {k: -v for k, v in dw.items()})
            xs = []
            hs = []
            rs = []
            ps = []
            ys = []
            gs = []
    return model, episode_returns