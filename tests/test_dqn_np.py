import gymnasium as gym
import numpy as np

from rl_basics.dqn_np import (
    ReplayBuffer,
    epsilon_by_step,
    init_qnet,
    q_backward,
    q_forward,
    td_loss_grad,
    td_targets,
    train_dqn,
)


def _net(seed=0):
    return init_qnet(4, 2, 6, np.random.default_rng(seed))


def test_qnet_shapes(todo):
    net = todo(_net)
    assert net["W1"].shape == (6, 4) and net["b1"].shape == (6,)
    assert net["W2"].shape == (2, 6) and net["b2"].shape == (2,)
    Q, h = todo(q_forward, net, np.zeros((8, 4)))
    assert Q.shape == (8, 2) and h.shape == (8, 6)


def test_q_backward_matches_numerical_gradient(todo):
    rng = np.random.default_rng(1)
    net = todo(_net)
    net["b1"] = rng.standard_normal(6) * 0.1
    X = rng.standard_normal((5, 4))
    dQ = rng.standard_normal((5, 2))

    def f(n):
        return float((dQ * q_forward(n, X)[0]).sum())

    _, h = todo(q_forward, net, X)
    grads = todo(q_backward, net, h, X, dQ)
    eps = 1e-5
    for k in ("W1", "b1", "W2", "b2"):
        assert grads[k].shape == net[k].shape, f"shape of grad {k}"
        num = np.zeros_like(net[k])
        for idx in np.ndindex(net[k].shape):
            old = net[k][idx]
            net[k][idx] = old + eps
            up = f(net)
            net[k][idx] = old - eps
            down = f(net)
            net[k][idx] = old
            num[idx] = (up - down) / (2 * eps)
        assert np.allclose(grads[k], num, atol=1e-4), f"gradient for {k} is wrong"


def test_replay_buffer_wraps_and_samples(todo):
    buf = todo(ReplayBuffer, 10, 4, np.random.default_rng(0))
    for i in range(25):
        todo(buf.add, np.full(4, i), i % 2, 1.0, np.full(4, i + 1), False)
    assert len(buf) == 10
    obs, a, r, nobs, term = todo(buf.sample, 32)
    assert obs.shape == (32, 4) and nobs.shape == (32, 4)
    assert a.shape == (32,) and np.issubdtype(a.dtype, np.integer)
    assert obs.min() >= 15  # oldest entries were overwritten
    assert np.allclose(nobs - obs, 1)  # transitions stay intact


def test_epsilon_schedule(todo):
    assert np.isclose(todo(epsilon_by_step, 0, 1.0, 0.1, 100), 1.0)
    assert np.isclose(epsilon_by_step(50, 1.0, 0.1, 100), 0.55)
    assert np.isclose(epsilon_by_step(100, 1.0, 0.1, 100), 0.1)
    assert np.isclose(epsilon_by_step(10_000, 1.0, 0.1, 100), 0.1)


def test_td_targets(todo):
    next_q = np.array([[1.0, 3.0], [5.0, 2.0]])
    y = todo(td_targets, next_q, np.array([1.0, 1.0]), np.array([0.0, 1.0]), 0.5)
    # first: 1 + 0.5 * max(1, 3) = 2.5 ; second terminated: just the reward
    assert np.allclose(y, [2.5, 1.0])


def test_td_loss_grad_only_taken_actions(todo):
    Q = np.array([[1.0, 2.0], [3.0, 4.0]])
    loss, dQ = todo(td_loss_grad, Q, np.array([1, 0]), np.array([0.0, 5.0]))
    # errors: Q[0,1] - 0 = 2 ; Q[1,0] - 5 = -2 -> mse = 4
    assert np.isclose(loss, 4.0)
    assert dQ.shape == Q.shape
    # d mean(e^2) / dQ = 2 e / B at the taken action, 0 elsewhere
    assert np.allclose(dQ, [[0.0, 2.0], [-2.0, 0.0]])


def test_train_dqn_runs(todo):
    net, returns = todo(train_dqn, gym.make("CartPole-v1"), total_steps=600, learning_starts=200)
    assert set(net) == {"W1", "b1", "W2", "b2"}
    assert len(returns) > 0
