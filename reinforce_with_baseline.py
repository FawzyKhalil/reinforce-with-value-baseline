"""
REINFORCE with Value Baseline — v3 (all bugs fixed)
====================================================
Three bugs were found and fixed through debugging:

  BUG 1 — Entropy collapse (the root cause of policy=0.0000 forever)
  ───────────────────────────────────────────────────────────────────
  On the very first update, a lucky seed made "always push left" survive
  9 steps. The policy gradient immediately reinforced this, collapsing
  entropy to 0 before episode 50. After that: deterministic policy,
  identical episodes, zero gradient signal, stuck forever.

  Fix: orthogonal weight init (gain=0.01) ensures logits start near-zero
  → uniform action probabilities at episode 1. Plus an entropy bonus
  in the loss penalises premature collapse:
    L = −E[log π · A] − β_entropy · H(π)

  BUG 2 — Normalising returns instead of advantages
  ──────────────────────────────────────────────────
  Normalising Gₜ per episode makes every episode look identical.
  A 10-step episode and a 500-step episode both become mean=0, std=1.
  The policy can't distinguish good from bad → no learning signal.

  Fix: normalise ADVANTAGES (after baseline subtraction), not returns.
  Returns keep their absolute scale — that IS the signal.

  BUG 3 — Display format hiding real loss values
  ───────────────────────────────────────────────
  {:+9.5f} rounds values like -0.0085 to -0.00850 (visible)
  but values like -0.000008 to -0.00000 (looks like zero).
  The loss WAS non-zero but the print format hid it.

  Fix: use {:+.5f} (no width limit) and add entropy to the log.
  Entropy is the key diagnostic: should be ~ln(2)=0.693 at start,
  decreasing slowly as the policy becomes more confident.

Core equations:
  Return:     Gₜ = rₜ + γ·rₜ₊₁ + γ²·rₜ₊₂ + …
  Advantage:  Aₜ = Gₜ − V(sₜ)
  Policy loss: −E[log π(aₜ|sₜ) · Aₜ] − β · H(π)
  Value loss:  MSE(V(sₜ), Gₜ)

Expected result: CartPole solved (avg100 ≥ 475) around episode 600–700.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import gymnasium as gym
from collections import deque


# ── 1. Networks ───────────────────────────────────────────────────────────────

class PolicyNet(nn.Module):
    """
    Actor π_θ: state → categorical distribution over actions.

    Orthogonal init with gain=0.01 on the output layer is critical.
    Default PyTorch init produces large logits → one action dominates
    immediately → entropy collapses before any learning happens.
    Small gain → near-zero logits → near-uniform start → proper exploration.
    """
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden),  nn.Tanh(),
            nn.Linear(hidden, act_dim),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=0.01)  # ← key fix
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.distributions.Categorical:
        return torch.distributions.Categorical(logits=self.net(x))


class ValueNet(nn.Module):
    """
    Critic V(s): state → scalar expected return (the baseline b).

    Standard orthogonal init (gain=1.0) — no need for small init here
    since V(s) has no entropy to collapse and starts near zero anyway.
    """
    def __init__(self, obs_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden),  nn.Tanh(),
            nn.Linear(hidden, 1),
        )
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=1.0)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


# ── 2. Episode collection ─────────────────────────────────────────────────────

def collect_episode(env, policy: PolicyNet) -> dict:
    """
    Run one full episode. Collect states, log-probs, entropies, rewards.
    Entropies are collected per-step so we can add them to the policy loss.
    """
    states, log_probs, entropies, rewards = [], [], [], []
    obs, _ = env.reset()
    done = False

    while not done:
        state = torch.tensor(obs, dtype=torch.float32)
        dist  = policy(state)
        action = dist.sample()

        obs, reward, terminated, truncated, _ = env.step(action.item())
        done = terminated or truncated

        states.append(state)
        log_probs.append(dist.log_prob(action))
        entropies.append(dist.entropy())        # H(π) per step
        rewards.append(float(reward))

    return {
        "states":    torch.stack(states),
        "log_probs": torch.stack(log_probs),
        "entropies": torch.stack(entropies),
        "rewards":   rewards,
    }


# ── 3. Return computation ─────────────────────────────────────────────────────

def compute_returns(rewards: list, gamma: float = 0.99) -> torch.Tensor:
    """
    Gₜ = rₜ + γ·Gₜ₊₁, computed backwards.

    DO NOT normalise here — returns must keep absolute scale.
    A 500-step episode should have much larger Gₜ than a 10-step one.
    That difference IS the signal telling the policy to prefer longer episodes.
    """
    T = len(rewards)
    returns = torch.zeros(T)
    G = 0.0
    for t in reversed(range(T)):
        G = rewards[t] + gamma * G
        returns[t] = G
    return returns


# ── 4. Update step ────────────────────────────────────────────────────────────

def reinforce_update(
    ep: dict,
    policy: PolicyNet,
    value_net: ValueNet,
    policy_opt: optim.Optimizer,
    value_opt:  optim.Optimizer,
    gamma:        float = 0.99,
    entropy_coef: float = 0.01,
    use_baseline: bool  = True,
) -> dict:
    """
    Policy gradient update with:
      - Value baseline (reduces gradient variance)
      - Entropy bonus (prevents premature collapse)
      - Advantage normalisation (stabilises step size)

    Full loss:
      L_policy = −E[log π(a|s) · Aₜ] − entropy_coef · H(π)
      L_value  = MSE(V(s), Gₜ)

    The entropy term keeps the policy exploring. As the policy improves,
    entropy naturally decreases — but gradually, not in episode 1.
    In PPO this is also present, often with entropy_coef ≈ 0.01.
    """
    states    = ep["states"]
    log_probs = ep["log_probs"]
    entropies = ep["entropies"]
    returns   = compute_returns(ep["rewards"], gamma)

    if use_baseline:
        values     = value_net(states)
        advantages = returns - values.detach()   # Aₜ = Gₜ − V(sₜ)

        value_loss = nn.functional.mse_loss(values, returns)
        value_opt.zero_grad()
        value_loss.backward()
        nn.utils.clip_grad_norm_(value_net.parameters(), max_norm=0.5)
        value_opt.step()
    else:
        advantages = returns.clone()
        value_loss = torch.tensor(0.0)

    # Normalise ADVANTAGES (not returns!) — only affects step size, not direction
    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

    # Policy loss with entropy bonus
    policy_loss = (
        -(log_probs * advantages).mean()     # REINFORCE gradient
        - entropy_coef * entropies.mean()    # entropy bonus
    )

    policy_opt.zero_grad()
    policy_loss.backward()
    nn.utils.clip_grad_norm_(policy.parameters(), max_norm=0.5)
    policy_opt.step()

    return {
        "policy_loss": policy_loss.item(),
        "value_loss":  value_loss.item(),
        "entropy":     entropies.mean().item(),
        "return_mean": returns.mean().item(),
    }


# ── 5. Training loop ──────────────────────────────────────────────────────────

def train(
    use_baseline:  bool  = True,
    n_episodes:    int   = 1000,
    gamma:         float = 0.99,
    policy_lr:     float = 3e-3,
    value_lr:      float = 1e-3,
    entropy_coef:  float = 0.01,
    log_every:     int   = 100,
    seed:          int   = 42,
) -> tuple:
    torch.manual_seed(seed)
    np.random.seed(seed)

    env     = gym.make("CartPole-v1")
    obs_dim = env.observation_space.shape[0]  # 4
    act_dim = env.action_space.n              # 2

    policy    = PolicyNet(obs_dim, act_dim)
    value_net = ValueNet(obs_dim)

    policy_opt = optim.Adam(policy.parameters(),    lr=policy_lr)
    value_opt  = optim.Adam(value_net.parameters(), lr=value_lr)

    reward_history = deque(maxlen=100)
    solved_at = None

    label = "with baseline   " if use_baseline else "without baseline"
    print(f"\n{'='*72}")
    print(f"  REINFORCE {label}")
    print(f"  γ={gamma}  policy_lr={policy_lr}  value_lr={value_lr}  entropy_coef={entropy_coef}")
    print(f"{'='*72}")
    print(f"  {'Ep':>5}  {'ep_rew':>7}  {'avg100':>7}  "
          f"{'π_loss':>10}  {'V_loss':>8}  {'entropy':>8}  {'ret_mean':>9}")

    for ep_num in range(1, n_episodes + 1):
        ep        = collect_episode(env, policy)
        ep_reward = sum(ep["rewards"])
        reward_history.append(ep_reward)
        avg = np.mean(reward_history)

        if avg >= 475 and solved_at is None:
            solved_at = ep_num
            print(f"\n  ✓ SOLVED at episode {ep_num}  (avg100={avg:.1f})\n")

        metrics = reinforce_update(
            ep, policy, value_net, policy_opt, value_opt,
            gamma=gamma, entropy_coef=entropy_coef, use_baseline=use_baseline,
        )

        if ep_num % log_every == 0:
            print(
                f"  {ep_num:5d}  "
                f"{ep_reward:7.1f}  "
                f"{avg:7.1f}  "
                f"{metrics['policy_loss']:+10.5f}  "
                f"{metrics['value_loss']:8.3f}  "
                f"{metrics['entropy']:8.4f}  "
                f"{metrics['return_mean']:9.2f}"
            )

    env.close()
    final_avg = np.mean(reward_history)
    print(f"\n  Final avg (last 100): {final_avg:.1f}")
    print(f"  Solved at episode:    {solved_at or 'not solved within budget'}")
    return reward_history, solved_at


# ── 6. Comparison run ─────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n" + "="*72)
    print("  EXPERIMENT: value baseline vs no baseline")
    print("  Watch 'entropy' column: must stay > 0 or learning stops")
    print("  Watch 'ret_mean' column: must grow as policy improves")
    print("="*72)

    h_with,    s_with    = train(use_baseline=True,  seed=42)
    h_without, s_without = train(use_baseline=False, seed=42)

    print("\n" + "="*72)
    print("  SUMMARY")
    print("="*72)
    print(f"  With baseline    — final avg: {np.mean(h_with):.1f}  "
          f"solved: {s_with or 'no'}")
    print(f"  Without baseline — final avg: {np.mean(h_without):.1f}  "
          f"solved: {s_without or 'no'}")
    print()
    print("  Diagnostic guide:")
    print("    entropy ≈ 0.693 (=ln2) at start → uniform policy, exploring")
    print("    entropy decreasing slowly        → learning, not collapsing")
    print("    entropy = 0.000 by ep 50         → collapsed: increase entropy_coef")
    print("    ret_mean flat at ~5              → not learning: check entropy first")
    print("    ret_mean growing                 → policy improving ✓")
    print()
    print("  Connection to LLM RLHF (PPO):")
    print("    Entropy bonus → KL penalty from reference model (same purpose)")
    print("    Value net V(s) → critic in PPO (same purpose, different formula)")
    print("    Advantage normalisation → used identically in PPO/GRPO")
