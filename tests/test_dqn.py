import gymnasium as gym
import numpy as np
import torch

from rl_basics.dqn import QNetwork, ReplayBuffer, train_dqn


def test_qnetwork_shape(todo):
    net = todo(QNetwork, 4, 2)
    assert net(torch.zeros(8, 4)).shape == (8, 2)


def test_replay_buffer_wraps_and_samples(todo):
    buf = todo(ReplayBuffer, 10, 4, seed=0)
    for i in range(25):
        todo(buf.add, np.full(4, i), i % 2, 1.0, np.full(4, i + 1), False)
    assert len(buf) == 10
    obs, a, r, nobs, term = todo(buf.sample, 32)
    assert obs.shape == (32, 4) and a.dtype == torch.int64
    assert obs.min() >= 15  # oldest entries were overwritten


def test_dqn_runs(todo):
    _, returns = todo(train_dqn, gym.make("CartPole-v1"), total_steps=2_000,
                      learning_starts=200)
    assert len(returns) > 0
