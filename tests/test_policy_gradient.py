import gymnasium as gym
import numpy as np
import torch

from rl_basics.policy_gradient import PolicyNetwork, discounted_returns, reinforce


def test_policy_network_outputs_logits(todo):
    net = todo(PolicyNetwork, 4, 2)
    logits = net(torch.zeros(8, 4))
    assert logits.shape == (8, 2)
    probs = torch.softmax(logits, dim=-1)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(8))


def test_discounted_returns(todo):
    G = todo(discounted_returns, [1.0, 1.0, 1.0], 0.5)
    assert np.allclose(G, [1.75, 1.5, 1.0])
    assert np.allclose(discounted_returns([0.0, 0.0, 1.0], 1.0), [1.0, 1.0, 1.0])


def test_reinforce_runs(todo):
    policy, returns = todo(reinforce, gym.make("CartPole-v1"), n_episodes=20)
    assert len(returns) == 20
    assert isinstance(policy, torch.nn.Module)
