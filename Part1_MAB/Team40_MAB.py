# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: percent
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Team 40 – Part 1: Multi-Armed Bandit
# ## Adaptive Credit Card Fraud Investigation
#
# **Deep Reinforcement Learning – Lab Assignment 1 (Prayogshala)**
#
# | Team member | Role |
# |---|---|
# | Gurpreet Singh Sodhi | Member |
# | Damanjot Singh | Member |
# | Prabhjot Singh | Member |
# | Akhil Sharma | Member |
# | Hardeep Singh Dhaloria | Member |
#
# Group number **G = 40**.

# %%
# Execution timestamp and Virtual Machine ID (required at the top of the notebook).
import datetime
import os
import platform
import socket

# If the Prayogshala dashboard shows a VM ID different from the one detected below, paste it here.
VM_ID_FROM_DASHBOARD = ""


def detect_vm_id():
    if VM_ID_FROM_DASHBOARD:
        return VM_ID_FROM_DASHBOARD
    for path in ("/etc/machine-id", "/var/lib/dbus/machine-id", "/sys/class/dmi/id/product_uuid"):
        try:
            with open(path) as f:
                value = f.read().strip()
            if value:
                return value
        except OSError:
            pass
    return socket.gethostname()


print("Execution timestamp :", datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z (UTC%z)"))
print("Virtual Machine ID  :", detect_vm_id())
print("Hostname            :", socket.gethostname())
print("Python / OS         :", platform.python_version(), "/", platform.platform())

# %% [markdown]
# ## 0. Setup and reproducibility
#
# All randomness comes from the group number. `random` and `numpy` are seeded with G as the brief asks.
# Each independent run gets its own `numpy.random.Generator` seeded with `G*100 + run`, so the same
# five seeds are reused for every strategy (common random numbers make the comparison fairer).

# %%
import random
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

G = 40
random.seed(G)
np.random.seed(G)

L = (G % 3) + 3          # number of amount clusters
N_ROUNDS = 50_000        # rounds per run, including the initial pull of every arm
N_RUNS = 5               # independent runs per configuration
RUN_SEEDS = [G * 100 + r for r in range(N_RUNS)]
EPSILONS = [0.01, 0.05, 0.10]
UCB_CS = [2.0, 0.5]      # c = 2 (required) and c = 0.5 (our choice: less exploration)

# The dataset is expected in ../data (repo layout) or next to the notebook (Prayogshala upload).
DATA_FILE = next(p for p in [Path("../data/fraudDataset.csv"), Path("fraudDataset.csv"), Path("data/fraudDataset.csv")] if p.exists())
FIG_DIR = Path("figures")
FIG_DIR.mkdir(exist_ok=True)

print(f"G = {G}, L = (G mod 3) + 3 = {L}")
print(f"Rounds per run = {N_ROUNDS}, runs per configuration = {N_RUNS}, run seeds = {RUN_SEEDS}")
print(f"epsilon values = {EPSILONS}, UCB c values = {UCB_CS}")
print("numpy", np.__version__, "| pandas", pd.__version__)

# %% [markdown]
# ## Task 1 – Dataset and environment design
#
# ### 1.1 Removing personal information
# The raw file has card numbers, names, gender, job and transaction ids. None of these are needed, so they are
# dropped straight after loading and only `amt`, `category` and `is_fraud` are kept.

# %%
raw = pd.read_csv(DATA_FILE)
print("Raw columns:", list(raw.columns))
print("Raw shape  :", raw.shape)

KEEP = ["amt", "category", "is_fraud"]
dropped = [c for c in raw.columns if c not in KEEP]
data = raw[KEEP].copy()
del raw  # make sure the personal columns are not used anywhere below
print("Dropped columns (personal or not needed):", dropped)
print("Columns used:", list(data.columns), "| rows:", len(data))
print("Missing values:", data.isna().sum().to_dict())

# %% [markdown]
# ### 1.2 Discretisation and arm encoding
# Amounts are split into L = 4 clusters by **quantiles** (`pd.qcut`), so each cluster holds roughly a quarter of the
# transactions. We chose quantiles over K-means because amounts are very skewed (max is above 22,000 while the
# median is about 47); K-means would put almost everything into one cluster.
#
# Clusters and merchant categories are coded from zero (categories in alphabetical order), and
# `arm_index = amount_cluster × M + category_index`.

# %%
data["amount_cluster"], bins = pd.qcut(data["amt"], q=L, labels=False, retbins=True)
categories = sorted(data["category"].unique())
M = len(categories)
cat_to_idx = {c: i for i, c in enumerate(categories)}
data["merchant_category"] = data["category"].map(cat_to_idx)
data["arm_index"] = data["amount_cluster"] * M + data["merchant_category"]

processed = data.rename(columns={"amt": "transaction_amount", "is_fraud": "fraud_label"})[
    ["transaction_amount", "amount_cluster", "merchant_category", "fraud_label", "arm_index"]
]

cluster_ranges = pd.DataFrame({
    "amount_cluster": range(L),
    "lower (exclusive, first inclusive)": np.round(bins[:-1], 2),
    "upper (inclusive)": np.round(bins[1:], 2),
    "transactions": processed.groupby("amount_cluster").size().values,
})
category_codes = pd.DataFrame({"merchant_category": range(M), "category": categories})

print(f"G = {G}, L = {L}, M = {M}, maximum possible arms L×M = {L * M}")
display(cluster_ranges)
display(category_codes)

# %%
# Per-arm statistics. Only arms that actually contain transactions are valid.
arm_stats = (processed.groupby("arm_index")
             .agg(amount_cluster=("amount_cluster", "first"),
                  merchant_category=("merchant_category", "first"),
                  transactions=("fraud_label", "size"),
                  frauds=("fraud_label", "sum"))
             .reset_index())
arm_stats["category"] = arm_stats["merchant_category"].map(dict(enumerate(categories)))
arm_stats["mu"] = arm_stats["frauds"] / arm_stats["transactions"]

all_arms = set(range(L * M))
empty_arms = sorted(all_arms - set(arm_stats["arm_index"]))
K = len(arm_stats)
print(f"Valid arms: {K} (empty arms removed: {empty_arms})")
print("\nFirst 10 processed rows:")
display(processed.head(10))

# %%
pd.set_option("display.max_rows", 100)
print("Transaction counts and empirical fraud probability for every valid arm (sorted by arm index):")
display(arm_stats[["arm_index", "amount_cluster", "merchant_category", "category", "transactions", "frauds", "mu"]]
        .style.format({"mu": "{:.4f}"}).hide(axis="index"))

mu = arm_stats["mu"].to_numpy()
mu_star = mu.max()
optimal_positions = np.flatnonzero(np.isclose(mu, mu_star))
print(f"mu* = {mu_star:.4f}; optimal arm(s): {arm_stats['arm_index'].iloc[optimal_positions].tolist()}")
print(f"Overall fraud rate = {processed['fraud_label'].mean():.4%}")

# %% [markdown]
# These µ values are only used by the environment (to know which transactions belong to an arm) and by the
# evaluation code (for regret). The learning policies never see them.
#
# ### 1.3 The `CardFraud` environment
# Each valid arm keeps the array of fraud labels of its transactions. `step(action)` samples one of them uniformly
# **with replacement** and returns the label as the reward. Because sampling is with replacement, the reward
# distribution of an arm never changes, so the problem stays stationary.
#
# Arms are referred to by position `0 … K-1` inside the agents; `arm_ids` maps a position back to its `arm_index`.

# %%
class CardFraud:
    """Stationary K-armed bandit built from the processed transactions."""

    def __init__(self, processed_df, seed=None):
        groups = processed_df.groupby("arm_index")["fraud_label"]
        self.arm_ids = np.array(sorted(groups.groups.keys()))
        self.labels = [groups.get_group(a).to_numpy() for a in self.arm_ids]
        self.k = len(self.arm_ids)
        # Hidden from the agent: kept only for evaluation (regret, optimal-pull share).
        self._mu = np.array([lbl.mean() for lbl in self.labels])
        self.rng = np.random.default_rng(seed)

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.t = 0
        return self.k  # nothing to observe except how many arms are available

    def step(self, action):
        """Investigate one random transaction from arm `action`; reward 1 if it is fraud, else 0."""
        lbl = self.labels[action]
        reward = int(lbl[self.rng.integers(len(lbl))])
        self.t += 1
        return reward


env = CardFraud(processed)
env.reset(seed=G)
print("Arms in environment:", env.k, "| five sample pulls of arm 0:", [env.step(0) for _ in range(5)])

# %% [markdown]
# **Why a bandit and not a sequential MDP?** Investigating one transaction does not change what the next
# transaction looks like. There is no state that carries over: the reward of an arm depends only on which arm is
# chosen, not on what was chosen before, and sampling with replacement keeps every arm's fraud rate fixed. So there
# are no transitions to plan over, and the only difficulty is choosing between exploring and exploiting arms.
# An MDP would be needed if, for example, investigations used up a budget per segment, or if fraudsters reacted to
# being investigated.

# %% [markdown]
# ## Shared agent code
# All strategies share the same bookkeeping: counts `N(k)` and estimates `Q(k)` start at zero, and after each pull
# `Q(k) ← Q(k) + (R − Q(k)) / N(k)`, where `N(k)` already includes the current pull. Ties are broken uniformly at
# random. Greedy, ε-greedy and UCB start by pulling every arm once (in random order); these K pulls count towards
# the 50,000 rounds.

# %%
def argmax_random_tie(values, rng):
    best = np.flatnonzero(values == values.max())
    return best[rng.integers(len(best))]


class Agent:
    name = "agent"
    init_pull_all = True

    def __init__(self, k, rng):
        self.k, self.rng = k, rng
        self.N = np.zeros(k)
        self.Q = np.zeros(k)
        self.init_order = rng.permutation(k) if self.init_pull_all else np.array([], dtype=int)

    def select(self, t):  # t = 1, 2, ... is the current round
        if t <= len(self.init_order):
            return self.init_order[t - 1]
        return self.choose(t)

    def update(self, a, r):
        self.N[a] += 1
        self.Q[a] += (r - self.Q[a]) / self.N[a]


class RandomAgent(Agent):
    name, init_pull_all = "Random", False

    def choose(self, t):
        return self.rng.integers(self.k)


class GreedyAgent(Agent):
    name = "Greedy"

    def choose(self, t):
        return argmax_random_tie(self.Q, self.rng)


class EpsilonGreedyAgent(Agent):
    def __init__(self, k, rng, epsilon):
        super().__init__(k, rng)
        self.epsilon = epsilon
        self.name = f"ε-Greedy (ε={epsilon})"

    def choose(self, t):
        if self.rng.random() < self.epsilon:
            return self.rng.integers(self.k)
        return argmax_random_tie(self.Q, self.rng)


class UCBAgent(Agent):
    def __init__(self, k, rng, c):
        super().__init__(k, rng)
        self.c = c
        self.name = f"UCB (c={c})"

    def choose(self, t):
        # N and Q are the values before this round's selection; every N >= 1 after initialisation.
        return argmax_random_tie(self.Q + self.c * np.sqrt(np.log(t) / self.N), self.rng)


CONFIGS = ([("Random", lambda k, rng: RandomAgent(k, rng)),
            ("Greedy", lambda k, rng: GreedyAgent(k, rng))]
           + [(f"ε-Greedy (ε={e})", lambda k, rng, e=e: EpsilonGreedyAgent(k, rng, e)) for e in EPSILONS]
           + [(f"UCB (c={c})", lambda k, rng, c=c: UCBAgent(k, rng, c)) for c in UCB_CS])

# %%
def run_once(make_agent, seed, env, n_rounds=N_ROUNDS, log=False):
    """One independent run with fresh estimates and counts. Returns per-round reward and pseudo-regret."""
    rng = np.random.default_rng(seed)
    env.reset(seed=int(rng.integers(2**32)))   # new sampling stream for this run
    agent = make_agent(env.k, rng)
    rewards = np.zeros(n_rounds)
    gaps = np.zeros(n_rounds)
    best = env._mu.max()
    gap_of = best - env._mu
    optimal = np.flatnonzero(np.isclose(env._mu, best))   # all tied optimal arms
    checkpoints = [env.k, 100, 1_000, 10_000, n_rounds]
    for t in range(1, n_rounds + 1):
        a = agent.select(t)
        r = env.step(a)
        agent.update(a, r)
        rewards[t - 1] = r
        gaps[t - 1] = gap_of[a]
        if log and t in checkpoints:
            top = np.argmax(agent.N)
            print(f"  t={t:>6}  cum reward={rewards[:t].sum():>7.0f}  cum regret={gaps[:t].sum():>9.2f}  "
                  f"most pulled arm={env.arm_ids[top]} ({agent.N[top] / t:.1%} of pulls, Q={agent.Q[top]:.3f})")
    optimal_share = agent.N[optimal].sum() / n_rounds
    return rewards, gaps, optimal_share


def run_all(env, log=True):
    """Every configuration, N_RUNS runs each, same seeds. Returns per-config arrays."""
    results = {}
    for name, make_agent in CONFIGS:
        t0 = time.time()
        cum_r, cum_g, opt = [], [], []
        if log:
            print(name)
        for i, seed in enumerate(RUN_SEEDS):
            rewards, gaps, share = run_once(make_agent, seed, env, log=log and i == 0)
            cum_r.append(np.cumsum(rewards))
            cum_g.append(np.cumsum(gaps))
            opt.append(share)
        results[name] = {"cum_reward": np.array(cum_r), "cum_regret": np.array(cum_g), "optimal_share": np.array(opt)}
        if log:
            print(f"  -> {N_RUNS} runs in {time.time() - t0:.1f}s\n")
    return results


def summarise(results):
    rows = []
    for name, res in results.items():
        final_r, final_g = res["cum_reward"][:, -1], res["cum_regret"][:, -1]
        rows.append({
            "Strategy": name,
            "Mean cumulative reward": final_r.mean(),
            "Std reward": final_r.std(ddof=1),
            "Mean cumulative regret": final_g.mean(),
            "Std regret": final_g.std(ddof=1),
            "Optimal pulls (%)": 100 * res["optimal_share"].mean(),
        })
    return pd.DataFrame(rows).set_index("Strategy")


base_env = CardFraud(processed)

# %% [markdown]
# ## Tasks 2–5 – Running every configuration
# Each configuration runs 5 times for 50,000 rounds. Printing every round isn't needed, so for the first run of each
# configuration we print a few checkpoints (t = K, 100, 1,000, 10,000 and 50,000).

# %%
start_all = time.time()
results = run_all(base_env)
print(f"All configurations finished in {time.time() - start_all:.1f}s")

# %% [markdown]
# ### Task 5 – Comparative performance
# Mean (and standard deviation) over the 5 runs at round 50,000. "Optimal pulls" is the share of all pulls that went
# to arms with µ = µ* (all ties counted). The last column is the best possible reward, 50,000 × µ*, for reference.

# %%
summary = summarise(results)
print(f"Best achievable expected reward = {N_ROUNDS} × µ* = {N_ROUNDS * mu_star:,.0f}")
display(summary.style.format("{:,.1f}"))
summary.to_csv("mab_summary.csv")

# %%
rounds = np.arange(1, N_ROUNDS + 1)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for name, res in results.items():
    axes[0].plot(rounds, res["cum_reward"].mean(axis=0), label=name)
    axes[1].plot(rounds, res["cum_regret"].mean(axis=0), label=name)
axes[0].set(title="Mean cumulative reward (frauds found)", xlabel="Round", ylabel="Cumulative reward")
axes[1].set(title="Mean cumulative pseudo-regret", xlabel="Round", ylabel="Cumulative regret")
for ax in axes:
    ax.grid(alpha=0.3)
axes[1].legend(fontsize=9)
plt.tight_layout()
plt.savefig(FIG_DIR / "cumulative_reward_regret.png", dpi=130)
plt.show()

# %%
# Zoom on the learning strategies (Random is far worse and squashes the scale), log x-axis to see the early rounds.
fig, ax = plt.subplots(figsize=(8, 5))
for name, res in results.items():
    if name != "Random":
        ax.plot(rounds, res["cum_regret"].mean(axis=0), label=name)
ax.set(xscale="log", title="Mean cumulative regret, learning strategies only (log x-axis)",
       xlabel="Round (log scale)", ylabel="Cumulative regret")
ax.axvline(K, color="grey", ls=":", lw=1)
ax.text(K * 1.05, ax.get_ylim()[1] * 0.9, "end of initial pulls", color="grey", fontsize=8)
ax.grid(alpha=0.3)
ax.legend(fontsize=9)
plt.tight_layout()
plt.savefig(FIG_DIR / "regret_learning_strategies_log.png", dpi=130)
plt.show()

# %% [markdown]
# ### Supplementary check – without the deterministic arm
# One arm (amount ≤ 9.63 in `gas_transport`, 63 transactions) is 100% fraud, so its very first pull returns 1 and
# Greedy locks onto it immediately. That makes the main experiment unusually easy for Greedy. To see how the
# strategies behave when the best segment is rare, we rerun everything with that arm removed. This is an
# extra experiment only; the main results above use all valid arms as the brief asks.

# %%
deterministic_arm = int(arm_stats.loc[arm_stats["mu"] == 1.0, "arm_index"].iloc[0])
env_no_det = CardFraud(processed[processed["arm_index"] != deterministic_arm])
print(f"Removed arm {deterministic_arm}; {env_no_det.k} arms remain; new µ* = {env_no_det._mu.max():.4f} "
      f"(arm {env_no_det.arm_ids[env_no_det._mu.argmax()]}); second best = {np.sort(env_no_det._mu)[-2]:.4f}")
results_sup = run_all(env_no_det, log=False)
summary_sup = summarise(results_sup)
print(f"Best achievable expected reward = {N_ROUNDS} × µ* = {N_ROUNDS * env_no_det._mu.max():,.0f}")
display(summary_sup.style.format("{:,.1f}"))
summary_sup.to_csv("mab_summary_without_deterministic_arm.csv")

greedy_opt = results_sup["Greedy"]["optimal_share"]
print("Greedy: share of pulls on the optimal arm in each run:", np.round(100 * greedy_opt, 1), "%")

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
for name, res in results_sup.items():
    axes[0].plot(rounds, res["cum_reward"].mean(axis=0), label=name)
    axes[1].plot(rounds, res["cum_regret"].mean(axis=0), label=name)
axes[0].set(title="Without deterministic arm: mean cumulative reward", xlabel="Round", ylabel="Cumulative reward")
axes[1].set(title="Without deterministic arm: mean cumulative regret", xlabel="Round", ylabel="Cumulative regret")
for ax in axes:
    ax.grid(alpha=0.3)
axes[1].legend(fontsize=9)
plt.tight_layout()
plt.savefig(FIG_DIR / "supplementary_without_deterministic_arm.png", dpi=130)
plt.show()

# %% [markdown]
# ## Discussion
#
# **What the data looks like.** Fraud is rare overall (0.39% of transactions), but it is very uneven across arms.
# Arm 2 (amount ≤ 9.63, `gas_transport`) has only 63 transactions and every one is fraud, so µ* = 1. The next best
# arms are far behind: arm 3 (≤ 9.63, `grocery_net`) at 0.066 and arm 53 (> 83.01, `shopping_net`) at 0.049.
# Two thirds of the arms are below 0.002, and the median arm has no fraud at all. From an investigation point of
# view the useful segments are small online or card-testing style purchases and large online shopping.
#
# **Which strategy worked best (main experiment, all 55 arms).**
# * **Greedy** got the highest reward (49,946 of a possible 50,000) and the lowest regret (53.7, all of it from the
#   55 initial pulls). This happened because arm 2 returns fraud on its first pull, so its estimate becomes 1 and
#   no other arm can beat it. All 5 runs behaved the same, so the standard deviation is 0.
# * **UCB with c = 0.5** came very close (regret 162, 99.7% optimal pulls). It spends a little extra on checking
#   the other arms early on and then almost stops exploring, because the bonus `c·√(ln t / N)` shrinks quickly for
#   arms with a large count gap.
# * **ε-greedy** regret grows roughly linearly with ε: about 555, 2,491 and 4,955 for ε = 0.01, 0.05 and 0.10. Once
#   arm 2 is found, every random pull is wasted, so the regret is roughly 54 (initial pulls) + ε × 50,000 × 0.98.
# * **UCB with c = 2** has more regret (2,223) than the other UCB setting, but less than ε-greedy with ε = 0.10.
#   Its bonus stays large for a long time, so it keeps re-checking every arm for the first few thousand rounds.
#   You can see this in the log-scale plot: its regret curve only flattens after about 10,000 rounds.
# * **Random** is the baseline. It finds about 1,150 frauds, which matches 50,000 × the average arm µ (0.023), and its
#   regret grows linearly.
#
# **Effect of exploration.** In the main experiment more exploration only costs reward, because the best arm is
# obvious after one pull. The supplementary run shows the opposite side. Without arm 2, the best arm's µ is only
# 0.066, so most first pulls return 0 and the estimates after initialisation are mostly ties at zero:
# * Greedy put essentially **0%** of its pulls on the optimal arm in every run. It sticks with whichever arm happened
#   to return fraud first. Its reward varies hugely between runs (std ≈ 1,054) depending on how lucky that first hit was.
# * ε = 0.05 did best (reward 2,851 of a possible 3,297, 65% optimal pulls). ε = 0.01 explores too little to find the
#   best arm reliably in 50,000 rounds (23%), and ε = 0.10 finds it but wastes more pulls.
# * UCB c = 2 is now close to random (3.5% optimal pulls). The gaps between arms are a few hundredths, but the bonus
#   term is still about 0.2 or more after 50,000 rounds, so UCB never commits. c = 0.5 is better (40%), which shows that c
#   has to match the scale of the rewards. With rewards this small, a smaller c, or a UCB variant based on the
#   Bernoulli variance, would fit better.
#
# **Why Greedy can fail with rare rewards.** With rewards that are almost always 0, one pull per arm tells you almost
# nothing. After initialisation most arms have Q = 0. As soon as any arm returns a single 1, its estimate is the only
# positive value and Greedy keeps pulling it, even if its true µ is small. Arms that happened to return 0 are never
# tried again, so their estimates are never corrected. The main experiment only worked for Greedy because the best
# arm was certain to return 1 on the first pull.
#
# **If fraud probabilities changed over time.** The sample-average update gives every past reward the same weight,
# so after many pulls the estimates barely move and the agent would be slow to notice that a segment has become
# riskier or safer. Greedy would be worst affected, because it only updates the arm it is already pulling. ε-greedy
# keeps sampling every arm a little, so it could eventually notice a change, but slowly. Standard UCB also adapts
# badly, because the bonus for an arm only grows with `ln t`. The usual fixes are a constant step size
# (`Q ← Q + α(R − Q)`, an exponential recency-weighted average), sliding-window or discounted UCB, or resetting
# the estimates when a change is detected. In practice fraud patterns do shift as fraudsters adapt, so one of these
# would be needed before deploying this.
#
# **Reproducibility.** G = 40, `random.seed(40)` and `numpy.random.seed(40)`. Run seeds are 4000–4004, the same for
# every configuration. The brief's parameters are N = 50,000 rounds (initial pulls included), 5 runs, ε ∈
# {0.01, 0.05, 0.10} and c ∈ {2, 0.5}. Amounts use quantile bins with L = 4, and categories are coded alphabetically.

# %% [markdown]
# ## Appendix – execution screenshots from Prayogshala
# Screenshots of this notebook running in the Prayogshala VM (with the timestamp and VM ID cell visible) are kept in
# the `screenshots/` folder next to the notebook and are displayed below.

# %%
from IPython.display import Image as IPImage
shots = sorted(p for p in Path("screenshots").glob("*") if p.suffix.lower() in {".png", ".jpg", ".jpeg"})
if not shots:
    print("No screenshots found in ./screenshots yet.")
for p in shots:
    print(p.name)
    display(IPImage(filename=str(p), width=900))
