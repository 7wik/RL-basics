"""Step 10 - GRPO (Group Relative Policy Optimization) in pure numpy, on a toy "LLM" task.

The task (RLVR in miniature: a verifiable reward, no reward model):
    prompt  = two digits (a, b), each 0..9
    answer  = one token from a vocabulary of 19 (the numbers 0..18)
    reward  = 1 if answer == a + b else 0

The "language model" is an MLP: one-hot(a) ++ one-hot(b) (20 inputs) -> relu -> 19 logits.
A real LLM produces many tokens per answer, but each prompt here gets a single-token answer,
so log pi(answer | prompt) is one log-softmax entry. (Extension at the bottom.)

GRPO is your PPO with the critic removed:

1. Sample a GROUP of G answers for every prompt from the current policy (pi_old).
2. Advantage of answer i = its reward standardized within its own group:
       A_i = (r_i - mean(r_group)) / (std(r_group) + eps)
   The group mean is the baseline: the same idea as your batch-standardized REINFORCE,
   but per prompt. No V(s) to learn. If every answer in a group gets the same reward
   (all right or all wrong), every A_i is 0 and that prompt teaches nothing.
3. Maximize the PPO clipped objective (reuse clipped_objective from ppo.py) minus a KL
   penalty that keeps the policy close to a frozen REFERENCE policy (the starting model):
       J = clipped_objective(new_logp, old_logp, A) - beta * mean(KL_i)
   with the k3 estimator DeepSeek uses (always >= 0, unbiased):
       KL_i = exp(ref_logp_i - new_logp_i) - (ref_logp_i - new_logp_i) - 1
       d KL_i / d new_logp_i = 1 - exp(ref_logp_i - new_logp_i)

Backprop to the logits (same last link as REINFORCE, now with a softmax over 19 tokens):
    d log softmax(z)[a] / d z = onehot(a) - softmax(z)

Why this matters: this is the algorithm behind DeepSeek-R1-style reasoning training
(Shao et al. 2024, "DeepSeekMath", arXiv 2402.03300). State = prompt, action = answer,
reward = a checker. Everything here carries over; a real LLM just has more tokens and
more parameters.

Shape of train_grpo, per iteration:
    sample prompts; for each, sample G answers from the current policy; store old_logp
    rewards -> group_advantages
    for epoch in range(n_epochs):
        forward, grpo_objective_grad, policy_backward, Adam step on the NEGATIVE gradient
    log the greedy accuracy on all 100 prompts

Milestone: greedy accuracy > 0.95 on all 100 (a, b) pairs within 400 iterations (well under a second).
Experiment once it works: train with beta = 0 (no KL penalty), and with DeepSeek's 0.04.
Predict what happens before you run it, then look at the policy's entropy on the prompts
it gets wrong.
Extension: two-token answers (tens digit, then ones digit). log pi(answer) becomes the SUM of
the two token log-probs, which is exactly how sequence-level rewards reach token-level gradients.
Test: uv run pytest tests/test_grpo.py
"""

import numpy as np  # noqa: F401

from rl_basics.optim import Adam  # noqa: F401
from rl_basics.ppo import clipped_objective  # noqa: F401

N_DIGITS = 10
VOCAB = 19  # answers 0..18


def encode(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Prompts -> X (B, 20): one-hot(a) in the first 10 columns, one-hot(b) in the last 10."""
    raise NotImplementedError


def init_policy(hidden: int, rng: np.random.Generator) -> dict:
    """{"W1": (hidden, 20), "b1": (hidden,), "W2": (VOCAB, hidden), "b2": (VOCAB,)}.
    Weights Gaussian / sqrt(fan_in), biases 0."""
    raise NotImplementedError


def policy_forward(policy: dict, X: np.ndarray):
    """X (B, 20) -> (logits (B, VOCAB), h (B, hidden))."""
    raise NotImplementedError


def log_softmax(logits: np.ndarray) -> np.ndarray:
    """Row-wise log softmax, numerically stable (subtract the row max first)."""
    raise NotImplementedError


def policy_backward(policy: dict, h: np.ndarray, X: np.ndarray, dlogits: np.ndarray) -> dict:
    """Gradient of sum_{i,v} dlogits[i, v] * logits[i, v] for every parameter.
    Same as your q_backward (with biases)."""
    raise NotImplementedError


def reward_fn(a: np.ndarray, b: np.ndarray, answers: np.ndarray) -> np.ndarray:
    """1.0 where answers == a + b, else 0.0."""
    raise NotImplementedError


def group_advantages(rewards: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """rewards (P, G), one row per prompt -> advantages (P, G), standardized within each row."""
    raise NotImplementedError


def grpo_objective_grad(logits: np.ndarray, answers: np.ndarray, old_logp: np.ndarray,
                        ref_logp: np.ndarray, advantages: np.ndarray,
                        clip_eps: float = 0.2, beta: float = 0.2):
    """All arguments flat over the N = P*G samples: logits (N, VOCAB), the rest (N,).
    Returns (J, dJ_dlogits): the objective to MAXIMIZE and its gradient w.r.t. logits (N, VOCAB).

    new_logp = log_softmax(logits)[i, answers[i]]
    J = clipped_objective(new_logp, old_logp, advantages, clip_eps) - beta * mean(KL_i)
    """
    raise NotImplementedError


def train_grpo(n_iters=400, prompts_per_iter=32, group_size=8, n_epochs=2, lr=1e-2,
               clip_eps=0.2, beta=0.2, hidden=64, seed=0):
    """Returns (policy, accuracy_history): greedy accuracy on all 100 prompts after each iteration.

    rng = np.random.default_rng(seed) for init, prompts and sampling.
    The reference policy is a frozen copy of the initial policy.
    """
    raise NotImplementedError
