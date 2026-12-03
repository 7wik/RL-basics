import numpy as np

from rl_basics.grpo import (
    VOCAB,
    encode,
    group_advantages,
    grpo_objective_grad,
    init_policy,
    log_softmax,
    policy_backward,
    policy_forward,
    reward_fn,
    train_grpo,
)


def test_encode_one_hot(todo):
    X = todo(encode, np.array([3, 0]), np.array([7, 9]))
    assert X.shape == (2, 20)
    assert X[0, 3] == 1 and X[0, 10 + 7] == 1 and X[0].sum() == 2
    assert X[1, 0] == 1 and X[1, 19] == 1 and X[1].sum() == 2


def test_policy_shapes(todo):
    pol = todo(init_policy, 8, np.random.default_rng(0))
    assert pol["W1"].shape == (8, 20) and pol["b1"].shape == (8,)
    assert pol["W2"].shape == (VOCAB, 8) and pol["b2"].shape == (VOCAB,)
    logits, h = todo(policy_forward, pol, np.zeros((5, 20)))
    assert logits.shape == (5, VOCAB) and h.shape == (5, 8)


def test_log_softmax_normalized_and_stable(todo):
    lp = todo(log_softmax, np.array([[1.0, 2.0, 3.0], [1000.0, 0.0, 0.0]]))
    assert np.allclose(np.exp(lp).sum(axis=1), 1.0)
    assert np.all(np.isfinite(lp)), "subtract the row max before exponentiating"
    assert np.isclose(lp[1, 0], 0.0) and np.isclose(lp[1, 1], -1000.0)


def test_policy_backward_matches_numerical_gradient(todo):
    rng = np.random.default_rng(1)
    pol = todo(init_policy, 6, np.random.default_rng(0))
    pol["b1"] = rng.standard_normal(6) * 0.1
    X = rng.standard_normal((4, 20))
    d = rng.standard_normal((4, VOCAB))

    def f(p):
        return float((d * policy_forward(p, X)[0]).sum())

    _, h = todo(policy_forward, pol, X)
    grads = todo(policy_backward, pol, h, X, d)
    eps = 1e-5
    for k in ("W1", "b1", "W2", "b2"):
        assert grads[k].shape == pol[k].shape, f"shape of grad {k}"
        num = np.zeros_like(pol[k])
        for idx in np.ndindex(pol[k].shape):
            old = pol[k][idx]
            pol[k][idx] = old + eps
            up = f(pol)
            pol[k][idx] = old - eps
            down = f(pol)
            pol[k][idx] = old
            num[idx] = (up - down) / (2 * eps)
        assert np.allclose(grads[k], num, atol=1e-4), f"gradient for {k} is wrong"


def test_reward_fn(todo):
    r = todo(reward_fn, np.array([1, 2, 9]), np.array([2, 2, 9]), np.array([3, 5, 18]))
    assert np.allclose(r, [1.0, 0.0, 1.0])


def test_group_advantages(todo):
    adv = todo(group_advantages, np.array([[1.0, 0.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]]))
    assert adv.shape == (2, 4)
    assert np.allclose(adv[0], [1, -1, -1, 1])  # mean 0.5, std 0.5
    assert np.allclose(adv[1], 0), "a group where every answer got the same reward teaches nothing"


def test_grpo_objective_without_drift_is_mean_advantage(todo):
    # policy hasn't moved (new = old = ref): ratio 1 everywhere and KL 0, so J = mean(A)
    rng = np.random.default_rng(0)
    logits = rng.standard_normal((5, VOCAB))
    answers = rng.integers(0, VOCAB, 5)
    lp = todo(log_softmax, logits)[np.arange(5), answers]
    adv = rng.standard_normal(5)
    J, _ = todo(grpo_objective_grad, logits, answers, lp, lp, adv, 0.2, 0.5)
    assert np.isclose(J, adv.mean())


def test_grpo_objective_gradient_matches_numerical(todo):
    rng = np.random.default_rng(2)
    N = 6
    logits = rng.standard_normal((N, VOCAB))
    answers = rng.integers(0, VOCAB, N)
    lp = todo(log_softmax, logits)[np.arange(N), answers]
    old_logp = lp + rng.uniform(-0.05, 0.05, N)  # ratios stay inside [0.8, 1.2]
    ref_logp = lp + rng.uniform(-0.5, 0.5, N)
    adv = rng.standard_normal(N)

    def J(z):
        return grpo_objective_grad(z, answers, old_logp, ref_logp, adv, 0.2, 0.3)[0]

    _, grad = todo(grpo_objective_grad, logits, answers, old_logp, ref_logp, adv, 0.2, 0.3)
    assert grad.shape == logits.shape
    eps = 1e-6
    num = np.zeros_like(logits)
    for idx in np.ndindex(logits.shape):
        z = logits.copy()
        z[idx] += eps
        up = J(z)
        z[idx] -= 2 * eps
        num[idx] = (up - J(z)) / (2 * eps)
    assert np.allclose(grad, num, atol=1e-5)


def test_train_grpo_learns_addition(todo):
    _, acc = todo(train_grpo, n_iters=60, seed=0)
    assert acc[-1] > acc[0] + 0.3, "greedy accuracy should climb well above where it started"
