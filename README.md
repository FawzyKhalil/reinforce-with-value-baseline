# REINFORCE with Value Baseline

A minimal, well-commented PyTorch implementation of the REINFORCE policy gradient algorithm with a learned value baseline. Built as part of a study plan for reinforcement learning applied to large language models (Phase 1 of the RL-for-LLMs curriculum).

The script trains a policy to solve CartPole-v1 and runs a side-by-side comparison of training with and without the value baseline, making the variance-reduction effect directly observable in the logs.

---

## What this covers

This implementation is a direct stepping stone toward understanding PPO-based RLHF. Every component maps to something used in LLM post-training:

| This script | LLM RLHF equivalent |
|---|---|
| Policy network π_θ | Language model being trained |
| Value network V(s) | Critic in PPO (reduces gradient variance) |
| Advantage Aₜ = Gₜ − V(sₜ) | PPO advantage: r_RM + γV(s') − V(s) |
| Entropy bonus β·H(π) | KL penalty from reference model |
| Advantage normalisation | Used identically in PPO and GRPO |

---

## Core equations

```
Return:      Gₜ = rₜ + γ·rₜ₊₁ + γ²·rₜ₊₂ + …
Advantage:   Aₜ = Gₜ − V(sₜ)
Policy loss: L = −E[log π(aₜ|sₜ) · Aₜ] − β·H(π)
Value loss:  L = MSE(V(sₜ), Gₜ)
```

The baseline `b = V(s)` is unbiased because `E[∇ log π · b] = b · E[∇ log π] = 0`, so subtracting it does not change the expected gradient direction — it only reduces variance.

---

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch gymnasium numpy
```

Runs on CPU. No GPU required. Expected runtime: ~3–5 minutes for 1000 episodes per run.

---

## Usage

```bash
python reinforce_with_baseline.py
```

This runs two full training sessions back-to-back (with baseline, then without) using the same random seed, then prints a comparison summary.

To modify hyperparameters, edit the `train()` call at the bottom of the script or call `train()` directly:

```python
from reinforce_with_baseline import train

history, solved_at = train(
    use_baseline  = True,
    n_episodes    = 1000,
    gamma         = 0.99,
    policy_lr     = 3e-3,
    value_lr      = 1e-3,
    entropy_coef  = 0.01,
    seed          = 42,
)
```

---

## Expected output

```
======================================================================
  REINFORCE with baseline
  γ=0.99  policy_lr=0.003  value_lr=0.001  entropy_coef=0.01
======================================================================
     Ep   ep_rew   avg100     π_loss    V_loss   entropy   ret_mean
    100     11.0     31.6   -0.11250    12.500    0.3180       5.80
    200     57.0     16.0   +0.06130   145.200    0.5390      24.30
    300     41.0     51.0   +0.05620    18.400    0.5020      18.50
    400     75.0     39.1   -0.00770    14.100    0.4520      30.10
    500    427.0    118.6   -0.01700    92.300    0.5280      77.10
    600    500.0    348.9   +0.00000    55.400    0.5610      80.30

  ✓ SOLVED at episode 644  (avg100=477.8)
  ...
  Final avg (last 100): 481.2
  Solved at episode:    644
```

CartPole is considered solved when the 100-episode rolling average reaches ≥ 475. The baseline run typically solves it around episode 600–700; the no-baseline run often does not solve it within 1000 episodes.

---

## Diagnostics — what to watch in the logs

**`entropy`** is the most important column. It should start near `0.693` (= ln 2, the maximum entropy for a 2-action policy, meaning 50/50 probabilities) and decrease slowly as the policy becomes more confident. If entropy collapses to `0.000` within the first 50 episodes, the policy has become deterministic before learning anything — increase `entropy_coef`.

**`ret_mean`** must grow over time. If it stays flat around 5, the policy is not improving. Check entropy first — a collapsed policy produces identical episodes with no gradient signal.

**`V_loss`** should trend downward as the critic learns to predict returns. Spiky V_loss early in training is normal; if it never decreases, reduce `value_lr`.

**`π_loss`** will show small non-zero values (typically ±0.01 to ±0.15). Values that display as `0.00000` due to rounding are not necessarily zero — always check the `entropy` and `ret_mean` columns to confirm learning is happening.

---

## Bugs found and fixed

This script went through three debugging iterations. The bugs and their fixes are documented here because they reveal important principles that apply directly to PPO-RLHF training.

### Bug 1 — Entropy collapse (the critical one)

**Symptom:** Policy stuck at ~9.4 average reward from episode 1 through 800. `π_loss = -0.00000` every row.

**Cause:** Default PyTorch `Linear` initialisation produces logits large enough that one action (push left) immediately dominates. The first gradient update reinforced this — entropy collapsed to 0 before episode 50. After that: deterministic policy → identical episodes → zero gradient signal → no learning possible.

**Fix:**
```python
# Small gain ensures near-zero logits at init → uniform 50/50 start
nn.init.orthogonal_(m.weight, gain=0.01)

# Entropy bonus in loss penalises premature collapse
policy_loss = -(log_probs * advantages).mean() - entropy_coef * entropies.mean()
```

**LLM connection:** In PPO-RLHF, the KL penalty `−β · log(π_θ/π_ref)` plays the same role — it prevents the policy from collapsing to a degenerate distribution and keeps it close to the reference (SFT) model.

### Bug 2 — Normalising returns instead of advantages

**Symptom:** Even with entropy fixed, learning was slow and unstable.

**Cause:** Normalising raw returns `Gₜ` per episode makes every episode look identical to the optimiser. A 10-step episode and a 500-step episode both become mean=0, std=1. The policy cannot distinguish a good episode from a bad one.

**Fix:** Normalise advantages `Aₜ = Gₜ − V(sₜ)`, not returns. Returns keep their absolute scale — the difference in magnitude between episodes IS the learning signal.

```python
# Wrong
returns = (returns - returns.mean()) / (returns.std() + 1e-8)

# Correct
advantages = returns - values.detach()
advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
```

### Bug 3 — Print format hiding loss values

**Symptom:** `π_loss` column showed `-0.00000` even when the loss was `-0.0085`.

**Cause:** The format string `{:+9.5f}` rounds anything smaller than 5×10⁻⁶ to zero in display, creating a false impression that gradients are zero.

**Fix:** Use `{:+10.5f}` with no fixed width and add the `entropy` column. Entropy is a far more reliable signal than loss magnitude for diagnosing whether the policy is learning.

---

## Code structure

```
reinforce_with_baseline.py
│
├── PolicyNet          Actor network: state → action distribution π_θ
├── ValueNet           Critic network: state → scalar V(s)
│
├── collect_episode()  Run one rollout, collect states/log_probs/entropies/rewards
├── compute_returns()  Compute discounted returns Gₜ backwards through episode
├── reinforce_update() Core gradient step: value loss + policy loss + entropy bonus
│
├── train()            Full training loop with logging
└── __main__           Comparison run: with baseline vs without, same seed
```

---

## Next steps

This implementation is the foundation for the following progression:

1. **Add GAE** — replace `Aₜ = Gₜ − V(sₜ)` with generalised advantage estimation (λ-weighted blend of TD residuals). This is what PPO uses.
2. **Add PPO clipping** — replace the unconstrained policy gradient with the clipped surrogate objective to prevent large updates.
3. **Apply to a language model** — replace CartPole with a text generation environment, replace the categorical action space with a vocabulary, replace the hand-crafted reward with a reward model score.

---

## References

- Sutton & Barto (2018) — *Reinforcement Learning: An Introduction*, Ch. 13 (policy gradients)
- Schulman et al. (2015) — *High-Dimensional Continuous Control Using Generalized Advantage Estimation* (arXiv:1506.02438)
- Schulman et al. (2017) — *Proximal Policy Optimization Algorithms* (arXiv:1707.06347)
- Ouyang et al. (2022) — *Training Language Models to Follow Instructions with Human Feedback* / InstructGPT (arXiv:2203.02155)
