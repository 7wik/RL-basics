import gymnasium as gym
import numpy as np

from rl_basics.policy_gradient import (
    discounted_returns,
    init_model,
    policy_backward,
    policy_forward,
    reinforce,
)


def _model(obs_dim=4, hidden=6, seed=0):
    return init_model(obs_dim, hidden, np.random.default_rng(seed))


def test_init_model_shapes(todo):
    m = todo(_model)
    assert m["W1"].shape == (6, 4) and m["W2"].shape == (6,)


def test_policy_forward(todo):
    m = todo(_model)
    p, h = todo(policy_forward, m, np.array([0.1, -0.2, 0.3, 0.05]))
    assert 0.0 < float(p) < 1.0
    assert h.shape == (6,) and (h >= 0).all()  # relu


def test_policy_backward_matches_numerical_gradient(todo):
    """Gradient check: compare your backward pass with finite differences of
    f(model) = sum_t c_t * logit_t."""
    rng = np.random.default_rng(1)
    m = todo(_model)
    X = rng.standard_normal((5, 4))
    c = rng.standard_normal(5)

    def f(model):
        logits = []
        for x in X:
            p, _ = policy_forward(model, x)
            logits.append(np.log(p) - np.log1p(-p))  # invert the sigmoid
        return float(np.dot(c, logits))

    eph = np.array([todo(policy_forward, m, x)[1] for x in X])
    grads = todo(policy_backward, m, eph, X, c)

    eps = 1e-5
    for k in ("W1", "W2"):
        assert grads[k].shape == m[k].shape
        num = np.zeros_like(m[k])
        for idx in np.ndindex(m[k].shape):
            old = m[k][idx]
            m[k][idx] = old + eps
            up = f(m)
            m[k][idx] = old - eps
            down = f(m)
            m[k][idx] = old
            num[idx] = (up - down) / (2 * eps)
        assert np.allclose(grads[k], num, atol=1e-4), f"gradient for {k} is wrong"


def test_discounted_returns(todo):
    G = todo(discounted_returns, [1.0, 1.0, 1.0], 0.5)
    assert np.allclose(G, [1.75, 1.5, 1.0])
    assert np.allclose(discounted_returns([0.0, 0.0, 1.0], 1.0), [1.0, 1.0, 1.0])


def test_reinforce_runs(todo):
    model, returns = todo(reinforce, gym.make("CartPole-v1"), n_episodes=20)
    assert len(returns) == 20
    assert set(model) == {"W1", "W2"}
