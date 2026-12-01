import gymnasium as gym
import numpy as np

from rl_basics.ppo import (
    clipped_objective,
    compute_gae,
    critic_backward,
    critic_forward,
    init_critic,
    train_ppo,
)


def _critic(seed=0):
    return init_critic(4, 6, np.random.default_rng(seed))


def test_critic_shapes(todo):
    c = todo(_critic)
    assert c["W1"].shape == (6, 4) and c["b1"].shape == (6,)
    assert c["W2"].shape == (6,) and c["b2"].shape == (1,)
    v, h = todo(critic_forward, c, np.zeros((8, 4)))
    assert v.shape == (8,) and h.shape == (8, 6)


def test_critic_backward_matches_numerical_gradient(todo):
    rng = np.random.default_rng(1)
    c = todo(_critic)
    c["b1"] = rng.standard_normal(6) * 0.1  # nonzero biases so their gradient is tested too
    X = rng.standard_normal((5, 4))
    dv = rng.standard_normal(5)

    def f(critic):
        return float(dv @ critic_forward(critic, X)[0])

    _, h = todo(critic_forward, c, X)
    grads = todo(critic_backward, c, h, X, dv)
    eps = 1e-5
    for k in ("W1", "b1", "W2", "b2"):
        assert grads[k].shape == c[k].shape, f"shape of grad {k}"
        num = np.zeros_like(c[k])
        for idx in np.ndindex(c[k].shape):
            old = c[k][idx]
            c[k][idx] = old + eps
            up = f(c)
            c[k][idx] = old - eps
            down = f(c)
            c[k][idx] = old
            num[idx] = (up - down) / (2 * eps)
        assert np.allclose(grads[k], num, atol=1e-4), f"gradient for {k} is wrong"


def test_gae_lambda_one_is_monte_carlo(todo):
    # V = 0 everywhere, gamma = lam = 1: advantages are plain returns-to-go
    adv, ret = todo(compute_gae, np.array([1.0, 1.0, 1.0]), np.zeros(3), np.zeros(3),
                    np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, 1.0]), 1.0, 1.0)
    assert np.allclose(adv, [3, 2, 1])
    assert np.allclose(ret, [3, 2, 1])


def test_gae_lambda_zero_is_td_error(todo):
    # A_t = r + V(s') (1 - terminated) - V(s); last step terminates, so its V(s') = 10 is ignored
    adv, ret = todo(compute_gae, np.array([1.0, 1.0, 1.0]), np.array([1.0, 2.0, 3.0]),
                    np.array([2.0, 3.0, 10.0]), np.array([0.0, 0.0, 1.0]),
                    np.array([0.0, 0.0, 1.0]), 1.0, 0.0)
    assert np.allclose(adv, [2, 2, -2])
    assert np.allclose(ret, [3, 4, 1])


def test_gae_truncation_bootstraps_and_episodes_dont_leak(todo):
    # step 0: truncated (done, not terminated) -> bootstrap from V(s') = 5,
    #         and step 1 belongs to the next episode, so it must not leak into A_0
    # step 1: terminated
    adv, _ = todo(compute_gae, np.array([1.0, 1.0]), np.zeros(2), np.array([5.0, 0.0]),
                  np.array([0.0, 1.0]), np.array([1.0, 1.0]), 1.0, 1.0)
    assert np.allclose(adv, [6, 1])


def test_clipped_objective_clips(todo):
    # ratio 1.5, A>0 -> min(1.5, 1.2) = 1.2 ; ratio 0.5, A<0 -> min(-0.5, -0.8) = -0.8
    L, grad = todo(clipped_objective, np.log([1.5, 0.5]), np.zeros(2), np.array([1.0, -1.0]), 0.2)
    assert np.isclose(L, (1.2 - 0.8) / 2)
    assert np.allclose(grad, [0.0, 0.0]), "clipped samples should get no gradient"


def test_clipped_objective_unclipped_gradient(todo):
    # ratio 1.1 inside [0.8, 1.2]: L = 1.1 * 2, dL/dlogp = ratio * A / N = 2.2
    L, grad = todo(clipped_objective, np.log([1.1]), np.zeros(1), np.array([2.0]), 0.2)
    assert np.isclose(L, 2.2)
    assert np.allclose(grad, [2.2])


def test_clipped_objective_min_keeps_gradient_when_ratio_moved_the_wrong_way(todo):
    # A>0 but ratio fell to 0.5 (outside the range): min(0.5, 0.8) = 0.5 is the UNclipped
    # term, so the gradient still pushes the action back up
    L, grad = todo(clipped_objective, np.log([0.5]), np.zeros(1), np.array([1.0]), 0.2)
    assert np.isclose(L, 0.5)
    assert np.allclose(grad, [0.5])


def test_train_ppo_runs(todo):
    actor, critic, returns = todo(train_ppo, gym.make("CartPole-v1"), total_steps=512, n_steps=128,
                                  n_epochs=2, minibatch_size=32)
    assert set(actor) == {"W1", "W2"}
    assert set(critic) == {"W1", "b1", "W2", "b2"}
    assert len(returns) > 0
