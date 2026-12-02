"""Optimizers for numpy parameter dicts, shared by ppo.py and dqn_np.py.

Adam (Kingma & Ba 2014), per parameter, t = number of steps so far:

    m <- b1 m + (1 - b1) g          (momentum: running average of the gradient)
    v <- b2 v + (1 - b2) g^2        (your RMSProp cache: running average of g^2)
    m_hat = m / (1 - b1^t)          (bias correction: m and v start at 0, so early
    v_hat = v / (1 - b2^t)           averages are too small; this undoes that)
    param -= lr * m_hat / (sqrt(v_hat) + eps)

Every weight moves about lr per step, whatever the scale of its gradient (that's
the RMSProp part), and in a direction smoothed over recent steps (momentum).

Test: uv run pytest tests/test_optim.py
"""

import numpy as np  # noqa: F401


class Adam:
    """Adam optimizer for a dict of numpy arrays. step() MINIMIZES: params -= ...

    Keep one m and one v per parameter (zeros, same shapes) and a step counter t.
    To maximize something (PPO's actor), pass the negative gradient.
    """

    def __init__(self, params: dict, lr: float = 3e-4, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = {p: np.zeros_like(v) for p, v in params.items()}
        self.v= {p: np.zeros_like(v) for p, v in params.items()}
        self.t = 0

    def step(self, params: dict, grads: dict) -> None:
        """Update params in place."""
        self.t += 1
        for p, g in grads.items():
            self.m[p] = self.beta1*self.m[p] + (1-self.beta1)*g
            self.v[p] = self.beta2*self.v[p] + (1-self.beta2)*(g**2)
            mhat = self.m[p]/(1-self.beta1**self.t)
            vhat = self.v[p]/(1-self.beta2**self.t)
            params[p] -= self.lr * mhat/(np.sqrt(vhat) + +self.eps)

            

