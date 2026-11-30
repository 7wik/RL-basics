"""Step 7 - DQN: Q-learning with a neural network instead of a table.

CartPole-v1's state is 4 continuous numbers, too many to tabulate. So Q(s, .)
becomes a network: input s, output one Q-value per action. Train it toward the
Q-learning target with a Huber/MSE loss.

Doing that naively diverges. The two DQN fixes, and the pieces you'll build:
    1. QNetwork      - small MLP: obs_dim -> hidden -> hidden -> n_actions
    2. ReplayBuffer  - store (s, a, r, s', terminated); sample random minibatches
                       (why does sampling randomly help?)
    3. Target network - a frozen copy of Q used to compute targets, synced every N steps
    4. train_dqn     - the loop: act epsilon-greedily (decay epsilon), store, sample, update

Target: r + gamma * max_a' Q_target(s', a') * (1 - terminated)

Milestone: average return > 400 on CartPole-v1 (500 is the max).
Reading: Mnih et al. 2015, "Human-level control through deep RL"; Sutton & Barto ch. 9 for function approximation.
Test:    uv run pytest tests/test_dqn.py
"""

import numpy as np  # noqa: F401
import torch  # noqa: F401
import torch.nn as nn


class QNetwork(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 128):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions)
        )

    def forward(self, x):
        return self.network(x)

class ReplayBuffer:
    """Fixed-capacity buffer; once full, overwrite the oldest transition.

    sample(batch_size) should return torch tensors:
        (obs [B, obs_dim] float32, actions [B] int64, rewards [B] float32,
         next_obs [B, obs_dim] float32, terminated [B] float32)
    """

    def __init__(self, capacity: int, obs_dim: int, seed=None):
        self.capacity = capacity
        self.obs_dim = obs_dim
        self.buffer = []
        if seed is not None:
            self.rng = np.random.default_rng(seed)

    def add(self, s, a, r, s_next, terminated):
        """Add a transition to the buffer."""
        if len(self.buffer) >= self.capacity:
            self.buffer.pop(0)
        self.buffer.append((s, a, r, s_next, terminated))

    def sample(self, batch_size: int):
        """Sample a batch of transitions from the buffer."""
        indices = self.rng.choice(len(self.buffer), size=batch_size, replace=True)
        batch = [self.buffer[i] for i in indices]
        obs, actions, rewards, next_obs, terminated = zip(*batch)
        return (torch.tensor(obs, dtype=torch.float32),
                torch.tensor(actions, dtype=torch.int64),
                torch.tensor(rewards, dtype=torch.float32),
                torch.tensor(next_obs, dtype=torch.float32),
                torch.tensor(terminated, dtype=torch.float32))

    def __len__(self):
        return len(self.buffer)


def train_dqn(env, total_steps=50_000, gamma=0.99, lr=5e-4, batch_size=64,
              buffer_size=50_000, learning_starts=1_000, target_update=500,
              eps_start=1.0, eps_end=0.05, eps_decay_steps=10_000, seed=0):
    """Returns (q_net, episode_returns)."""
    env.reset(seed=seed)
    q_net = QNetwork(env.observation_space.shape[0], env.action_space.n)
    target_net = QNetwork(env.observation_space.shape[0], env.action_space.n)
    target_net.load_state_dict(q_net.state_dict())
    optimizer = torch.optim.Adam(q_net.parameters(), lr=lr)
    replay_buffer = ReplayBuffer(buffer_size, env.observation_space.shape[0], seed=seed)
    def epsilon_greedy(q_values, epsilon, rng):
        if rng.random() < epsilon:
            return rng.integers(len(q_values))
        else:
            return int(torch.argmax(q_values).item())
    decay = (eps_start - eps_end) / eps_decay_steps
    epsilon = eps_start
    rng = np.random.default_rng(seed)
    criterion = nn.MSELoss()
    episode_returns = []
    for step in range(total_steps):
        if step == 0 or done:
            state, _ = env.reset()
            total_reward = 0.0
        # Epsilon-greedy action selection
        q_values = q_net(torch.tensor(state, dtype=torch.float32).unsqueeze(0))
        action = epsilon_greedy(q_values[0], epsilon, rng)
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        total_reward += reward
        replay_buffer.add(state, action, reward, next_state, float(terminated))
        state = next_state
        if done:
            episode_returns.append(total_reward)
        # Update epsilon
        if step < eps_decay_steps:
            epsilon -= decay
            epsilon = max(epsilon, eps_end)
        # Start training after learning_starts steps
        if step >= learning_starts and len(replay_buffer) >= batch_size:
            obs_batch, actions_batch, rewards_batch, next_obs_batch, terminated_batch = replay_buffer.sample(batch_size)
            q_values_next = target_net(next_obs_batch).max(dim=1)[0]
            targets = rewards_batch + gamma * q_values_next * (1 - terminated_batch)
            q_values_current = q_net(obs_batch).gather(1, actions_batch.unsqueeze(1)).squeeze(1)
            loss = criterion(q_values_current, targets.detach())
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        # Update target network
        if step % target_update == 0:
            target_net.load_state_dict(q_net.state_dict())
    return q_net, episode_returns
