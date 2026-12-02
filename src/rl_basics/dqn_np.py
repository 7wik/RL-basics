"""Step 7, again - DQN in pure numpy.

Same algorithm as dqn.py, but you write the network, the backprop and the
optimizer, so nothing is hidden. (dqn.py stays, so notebook 03 keeps working.)

Q-learning, your cliff-walking update, with a network instead of a table:

    target  y = r + gamma * max_a' Q_target(s', a') * (1 - terminated)
    loss      = mean over the batch of (Q(s, a) - y)^2

Only Q(s, a) for the action actually TAKEN is in the loss. The other actions'
outputs get zero gradient: the network outputs all Q values at once, but each
transition only tells you about one of them.

The pieces:

1. Q-network: obs -> relu(W1 x + b1) -> W2 h + b2, one output per action.
   Biases needed, like PPO's critic: Q(upright state ~ 0) should be ~ +100.

       W1: (hidden, obs_dim)  b1: (hidden,)  W2: (n_actions, hidden)  b2: (n_actions,)

   q_backward is the matrix version of your policy_backward: the upstream
   gradient is now (B, n_actions) instead of (B,).

2. Replay buffer: fixed-size numpy arrays used as a ring (index wraps around),
   so adding is O(1) and old transitions get overwritten. Sample uniformly.
   Store `terminated`, NOT `done`: a time-limit truncation is not a real end,
   so its target should still bootstrap (the bug you found in the torch version).

3. Target network: a frozen copy of the weights ({k: v.copy() ...}) used for y,
   re-synced every `target_update` steps. Without it, every gradient step also
   moves the target (chasing your own tail).

4. Epsilon schedule: linear from eps_start to eps_end over eps_decay_steps, then flat.

5. Adam from optim.py.

Shape of train_dqn, every env step:
    act epsilon-greedy on q_forward(net, s)
    step env, buffer.add(s, a, r, s', terminated), reset on done
    if step >= learning_starts:
        sample a batch; y = td_targets(q_forward(target, s')...)
        Q, h = q_forward(net, s);  loss, dQ = td_loss_grad(Q, a, y)
        adam.step(net, q_backward(net, h, s, dQ))
    every target_update steps: target = copy of net

Milestone: last-20-episode average > 250 on CartPole-v1 in 50k steps (~6 s).
DQN on CartPole is noisy; expect curves that wobble even after learning.
Reading: Mnih et al. 2015, "Human-level control through deep RL" (Nature).
Test:    uv run pytest tests/test_dqn_np.py
"""

import numpy as np  # noqa: F401

from rl_basics.optim import Adam  # noqa: F401
from collections import deque


def init_qnet(obs_dim: int, n_actions: int, hidden: int, rng: np.random.Generator) -> dict:
    """{"W1", "b1", "W2", "b2"} with the shapes above. Weights Gaussian / sqrt(fan_in), biases 0."""
    w1 = rng.standard_normal((obs_dim, hidden))/np.sqrt(obs_dim)
    w2 = rng.standard_normal((hidden, n_actions))/np.sqrt(hidden)
    return {"W1": w1, "W2": w2, "b1": np.zeros(hidden), "b2": np.zeros(n_actions)}


def q_forward(net: dict, X: np.ndarray):
    """X (B, obs_dim) -> (Q (B, n_actions), h (B, hidden))."""
    w1, w2 = net["W1"], net["W2"]
    h = np.maximum(X @ w1 + net["b1"], 0)
    out = h @ w2 + net["b2"]
    return out, h



def q_backward(net: dict, h: np.ndarray, X: np.ndarray, dQ: np.ndarray) -> dict:
    """Gradient of sum_{i,a} dQ[i, a] * Q[i, a] for every parameter (same keys/shapes as net)."""
    _, w2 = net["W1"], net["W2"]
    dw2 = h.T @ dQ
    db2 = dQ.sum(axis=0)
    dh = np.dot(dQ, w2.T)
    dh[h <= 0] = 0
    db1 = dh.sum(axis=0)
    dw1 = np.dot(X.T, dh)
    return {"W1": dw1, "W2": dw2, "b1": db1, "b2": db2}


class ReplayBuffer:
    """Ring buffer of (s, a, r, s', terminated) in preallocated numpy arrays."""

    def __init__(self, capacity: int, obs_dim: int, rng: np.random.Generator):
        self.capacity = capacity
        self.obs_dim = obs_dim
        self.rng = rng
        self.buffer = deque()

    def add(self, s, a, r, s_next, terminated) -> None:
        self.buffer.append([s, a, r, s_next, terminated])
        if len(self.buffer) > self.capacity:
            self.buffer.popleft()

    def sample(self, batch_size: int):
        """Uniform random batch: (obs (B, obs_dim), actions (B,) int, rewards (B,),
        next_obs (B, obs_dim), terminateds (B,) float)."""
        indexes = self.rng.integers(0, len(self.buffer), size=batch_size)
        xs = []
        actions = []
        rs = []
        x_primes = []
        ts = []
        for i in indexes:
            s, a, r, s_next, terminated = self.buffer[i]
            xs.append(s)
            actions.append(a)
            rs.append(r)
            x_primes.append(s_next)
            ts.append(terminated)
        return np.array(xs), np.array(actions), np.array(rs), np.array(x_primes), np.array(ts)

    def __len__(self) -> int:
        return len(self.buffer)


def epsilon_by_step(step: int, eps_start=1.0, eps_end=0.05, eps_decay_steps=10_000) -> float:
    """Linear decay from eps_start to eps_end over eps_decay_steps, then eps_end."""
    raise NotImplementedError


def td_targets(next_q_target: np.ndarray, rewards: np.ndarray, terminateds: np.ndarray,
               gamma: float) -> np.ndarray:
    """next_q_target (B, n_actions) = Q_target(s', .)  ->  y (B,)."""
    target = rewards + gamma*next_q_target.max(axis=1)*(1-terminateds)
    return target


def td_loss_grad(Q: np.ndarray, actions: np.ndarray, targets: np.ndarray):
    """MSE between Q[i, actions[i]] and targets[i]. Returns (loss, dQ) where dQ has
    Q's shape and is zero everywhere except the taken actions."""
    dq = np.zeros_like(Q)
    n = len(Q)
    diff = Q[np.arange(n), actions] - targets
    loss = np.mean(np.square(diff))
    dq[np.arange(n), actions] = 2*diff/float(n)
    return loss, dq



def train_dqn(env, total_steps=50_000, gamma=0.99, lr=5e-4, batch_size=64,
              buffer_size=50_000, learning_starts=1_000, target_update=100,
              eps_start=1.0, eps_end=0.05, eps_decay_steps=10_000, hidden=128, seed=0):
    """Returns (net, episode_returns).

    rng = np.random.default_rng(seed) for init, exploration and the buffer;
    env.reset(seed=seed) at the start, env.reset(seed=seed + episode) after each episode.
    """
    episode_returns = []
    rng = np.random.default_rng(seed)
    n_actions = env.action_space.n                # 2 for CartPole
    obs_dim   = env.observation_space.shape[0]    # 4 for CartPole
    model = init_qnet(obs_dim, n_actions, hidden, rng)
    target_model = {k: v.copy() for k, v in model.items()}
    buffer = ReplayBuffer(buffer_size, obs_dim, rng)
    eps = eps_start
    eps_diff = (eps_start-eps_end)/eps_decay_steps
    done = False
    n_episodes = 0
    adam = Adam(model, lr=lr)

    def epsilon_greedy(q_values, epsilon, rng):
        if rng.random() < epsilon:
            return rng.integers(n_actions)
        return int(q_values.argmax(axis=1)[0])
    
    for i in range(total_steps):
        if i % target_update == 0:
            target_model = {k: v.copy() for k, v in model.items()}
        if i == 0 or done:
            if done:
                episode_returns.append(total_reward)
            s, _ = env.reset(seed=seed+n_episodes)
            done = False
            total_reward = 0.0
            n_episodes += 1
        q_value, _ = q_forward(model, s.reshape((1, -1)))
        # print(q_value.shape)
        action = epsilon_greedy(q_value, eps, rng)
        s_new, r, terminated, truncated, _  = env.step(action)
        total_reward += r
        if terminated or truncated:
            done = True
        buffer.add(s, action, r, s_new, terminated)
        s = s_new
        if i >= learning_starts and len(buffer) >= batch_size:
            x_batch, a_batch, r_batch, x_new_batch, terminated_batch = buffer.sample(batch_size)
            q_batch_pred, h_batch = q_forward(model, x_batch)
            q_batch_next, _ = q_forward(target_model, x_new_batch)
            target_batch = td_targets(q_batch_next, r_batch, terminated_batch, gamma)
            _, dQ = td_loss_grad(q_batch_pred, a_batch, target_batch)
            dW = q_backward(model, h_batch, x_batch, dQ)
            adam.step(model, dW)
            # below is naive-SGD udpate
            # for k, _ in dW.items():
            #     model[k] -= dW[k]*lr
                # model["W2"] -= dW["W2"]*lr
        eps = max(eps-eps_diff, eps_end)


    return model, episode_returns



if __name__ == "__main__":
    rng = np.random.default_rng(seed=10)
    model = init_qnet(10, 5, 5, rng)
    print(q_forward(model, np.ones((2, 10))).sum())