# RL basics

Implementing reinforcement learning algorithms from scratch: small, readable
code, each piece tested on an environment.

Every file in `src/rl_basics/` is a **stub**: signatures, docstrings explaining
the idea and the update rule, and `raise NotImplementedError` for you to replace.
Tests in `tests/` skip until you implement the function they cover, then check it.

## Setup

```bash
uv sync
uv run pytest            # everything is skipped at first
uv run pytest tests/test_bandits.py -v   # work one step at a time
```

## Roadmap

| # | Topic | File | Test env | Done |
|---|-------|------|----------|------|
| 1 | Bandits: ε-greedy, UCB, exploration vs. exploitation | `bandits.py`, `utils.py` | k-armed testbed (`envs/bandit.py`) | [ ] |
| 2 | Gridworld env: `reset` / `step` / model `P` | `envs/gridworld.py` | `tests/test_gridworld.py` | [ ] |
| 3 | DP: policy evaluation, policy iteration, value iteration | `dp.py` | your GridWorld, FrozenLake | [ ] |
| 4 | Monte Carlo prediction & control | `monte_carlo.py` | FrozenLake, Blackjack | [ ] |
| 5 | TD(0), SARSA vs. Q-learning | `td.py` | CliffWalking | [ ] |
| 6 | Expected SARSA, Double Q-learning, n-step TD | `td.py` | CliffWalking | [ ] |
| 7 | Function approximation → DQN (replay buffer, target net); then again in numpy | `dqn.py`, `dqn_np.py` | CartPole | [ ] |
| 8 | Policy gradient: REINFORCE in pure numpy (Karpathy-style backprop + RMSProp) | `policy_gradient.py` | CartPole | [ ] |
| 9 | PPO in numpy: critic, GAE, clipped objective, Adam | `ppo.py` | CartPole | [ ] |
| 10 | GRPO in numpy: group-relative advantages, KL to a reference policy, on a toy verifiable-reward task | `grpo.py` | a + b (RLVR toy) | [ ] |

`experiments/` is for your own scripts that run an algorithm and plot learning
curves (e.g. reproduce Sutton & Barto fig 2.2 for bandits, example 6.6 for the cliff).

## Reference

Sutton & Barto, *Reinforcement Learning: An Introduction* (2nd ed.), free at
http://incompleteideas.net/book/the-book-2nd.html. Each stub names the sections it follows.
