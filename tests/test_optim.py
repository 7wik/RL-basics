import numpy as np

from rl_basics.optim import Adam


def test_adam_first_step_moves_by_lr(todo):
    # after bias correction, the first step is lr * g / |g| = lr in the direction of -g
    params = {"x": np.array([1.0, -1.0])}
    opt = todo(Adam, params, lr=0.1)
    todo(opt.step, params, {"x": np.array([2.0, -0.5])})
    assert np.allclose(params["x"], [0.9, -0.9])


def test_adam_minimizes_quadratic(todo):
    params = {"x": np.array([3.0])}
    opt = todo(Adam, params, lr=0.1)
    for _ in range(500):
        todo(opt.step, params, {"x": 2 * params["x"]})  # gradient of x^2
    assert abs(params["x"][0]) < 0.05
