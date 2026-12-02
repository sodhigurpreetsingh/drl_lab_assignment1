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
# # Team 40 – Part 2: Dynamic Programming
# ## Optimal Inventory Management Using Value Iteration and Policy Iteration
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

# %%
import math
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

G = 40
random.seed(G)
np.random.seed(G)

N_PRODUCTS = (G % 3) + 2      # n = 3
HORIZON = 12
GAMMA = 1.0
THETA = 1e-3
DELTA = 10                    # discretisation step (reduced automatically if a bound becomes 0)
N_SIM = 100                   # simulated 12-month demand trajectories
SIM_SEED = G                  # seed for the shared demand trajectories
SCENARIOS = [(0.8, 0.2), (1.0, 0.6), (1.2, 0.2)]   # (demand multiplier, probability)

DATA_FILE = next(p for p in [Path("../data/InventoryDataset.csv"), Path("InventoryDataset.csv"), Path("data/InventoryDataset.csv")] if p.exists())
FIG_DIR = Path("figures")
FIG_DIR.mkdir(exist_ok=True)

print(f"G = {G}, n = (G mod 3) + 2 = {N_PRODUCTS}, horizon = {HORIZON}, γ = {GAMMA}, θ = {THETA}, Δ = {DELTA}")
print(f"Simulation: {N_SIM} trajectories, seed {SIM_SEED}; demand scenarios {SCENARIOS}")
print("numpy", np.__version__, "| pandas", pd.__version__)

# %% [markdown]
# ## 1. Dataset preparation
#
# The file has no columns literally named *Product*, *Quantity Ordered* or *Cost per Unit*. We map them as follows:
#
# | Brief | Column used | Reason |
# |---|---|---|
# | Product | `ProductName` | product identifier |
# | Quantity Ordered | `OrderItemQuantity` | units in the order line |
# | Cost per Unit | `ProductStandardCost` | what the warehouse pays per unit. `PerUnitPrice` looks like a selling price and jumps around for the same product (e.g. 16.99 to 2,009), so it is not a purchase cost |
#
# Demand is aggregated per product and calendar month. Order lines are first summed within each
# (year, month). Each of the 12 calendar months then gets the mean of those totals over the years in which that month
# appears. Unit cost is the mean `ProductStandardCost` of the order lines in that calendar month.

# %%
inv = pd.read_csv(DATA_FILE)
inv["OrderDate"] = pd.to_datetime(inv["OrderDate"], format="%d-%b-%y")
inv = inv.rename(columns={"ProductName": "product", "OrderItemQuantity": "quantity", "ProductStandardCost": "unit_cost"})
print("Rows:", len(inv), "| products:", inv["product"].nunique(),
      "| date range:", inv["OrderDate"].min().date(), "to", inv["OrderDate"].max().date())
print("Missing values in used columns:", inv[["product", "quantity", "unit_cost", "OrderDate"]].isna().sum().to_dict())
print("Order lines per product:", inv["product"].value_counts().describe()[["mean", "50%", "max"]].to_dict())

# %%
# Product selection with the group seed: np.random.seed(G) was set above and this is the first numpy draw.
products_all = np.array(sorted(inv["product"].unique()))
selected = list(np.random.choice(products_all, size=N_PRODUCTS, replace=False))
print("Selected products:", selected)
display(inv[inv["product"].isin(selected)][["product", "OrderDate", "quantity", "unit_cost"]].sort_values(["product", "OrderDate"]))

# %% [markdown]
# ### Filling missing months
# Most products in this file have only one or two order lines in five years, so most calendar months have no data.
#
# * **Missing demand** is filled with the mean of the product's observed monthly demands. A month with no order line in
#   this extract most likely means it was not recorded, not that nobody wanted the product. Filling with 0 would leave
#   11 of 12 months with zero demand, and the problem would become trivial.
# * **Missing cost** is filled with the product's mean unit cost across all its order lines. In this dataset
#   `ProductStandardCost` does not change for a given product, so this makes no practical difference.
#
# One consequence is that demand is almost flat over the year for all three products. We note this when
# interpreting the policies.

# %%
def monthly_profile(df, product):
    p = df[df["product"] == product].copy()
    p["year"], p["month"] = p["OrderDate"].dt.year, p["OrderDate"].dt.month
    ym = p.groupby(["year", "month"]).agg(quantity=("quantity", "sum"), unit_cost=("unit_cost", "mean")).reset_index()
    by_month = ym.groupby("month").agg(demand=("quantity", "mean"), unit_cost=("unit_cost", "mean"))
    prof = pd.DataFrame(index=pd.RangeIndex(1, 13, name="month"))
    prof["observed_demand"] = by_month["demand"]
    prof["observed_cost"] = by_month["unit_cost"]
    prof["demand"] = prof["observed_demand"].fillna(prof["observed_demand"].mean())
    prof["unit_cost"] = prof["observed_cost"].fillna(p["unit_cost"].mean())
    prof["filled"] = prof["observed_demand"].isna()
    return prof


profiles = {p: monthly_profile(inv, p) for p in selected}
for p, prof in profiles.items():
    print(f"\n{p}")
    display(prof.style.format({"observed_demand": "{:.1f}", "observed_cost": "{:.2f}", "demand": "{:.1f}", "unit_cost": "{:.2f}"}))

# %% [markdown]
# ### Group-specific parameters
# * Capacity `C = 2 × max monthly demand`, rounded **down** to a multiple of Δ.
# * Maximum order `Xmax = ⌈0.75 × average monthly demand⌉`, rounded **down** to a multiple of Δ.
# * Initial inventory `= 50% of average monthly demand`, rounded to the **nearest** multiple of Δ (halves round up).
# * Nominal demand `d_i` is rounded to the nearest multiple of Δ. The low/normal/high outcomes `0.8d_i, d_i, 1.2d_i`
#   are rounded to the nearest multiple of Δ again, and identical outcomes are merged by adding their probabilities.
# * Purchase cost `c_i` = monthly average unit cost, holding `h_i = 0.05c_i`, shortage `p_i = 2c_i`.
# * If C or Xmax ends up as 0, Δ is reduced by 1 until both are positive.

# %%
def round_nearest(x, step):
    return int(math.floor(x / step + 0.5)) * step


def round_down(x, step):
    return int(math.floor(x / step + 1e-9)) * step


@dataclass
class InventoryConfig:
    name: str
    delta: int
    capacity: int
    x_max: int
    initial_inventory: int
    nominal_demand: list            # d_i for i = 1..12 (already rounded to Δ)
    unit_cost: list                 # c_i
    holding_cost: list              # h_i
    shortage_cost: list             # p_i
    demand_outcomes: list = field(default_factory=list)   # per month: list of (demand, probability)
    horizon: int = HORIZON


def demand_distribution(d, delta, scenarios=SCENARIOS):
    merged = {}
    for mult, prob in scenarios:
        w = round_nearest(mult * d, delta)
        merged[w] = merged.get(w, 0.0) + prob
    return sorted(merged.items())


def build_config(product, prof, delta=DELTA, shortage_multiplier=2.0):
    avg, mx = prof["demand"].mean(), prof["demand"].max()
    while True:
        capacity = round_down(2 * mx, delta)
        x_max = round_down(math.ceil(0.75 * avg), delta)
        if capacity > 0 and x_max > 0:
            break
        delta -= 1
    c = prof["unit_cost"].tolist()
    d = [round_nearest(v, delta) for v in prof["demand"]]
    return InventoryConfig(
        name=product, delta=delta, capacity=capacity, x_max=x_max,
        initial_inventory=min(round_nearest(0.5 * avg, delta), capacity),
        nominal_demand=d, unit_cost=c,
        holding_cost=[0.05 * ci for ci in c], shortage_cost=[shortage_multiplier * ci for ci in c],
        demand_outcomes=[demand_distribution(di, delta) for di in d],
    )


configs = {p: build_config(p, profiles[p]) for p in selected}
config_table = pd.DataFrame([{
    "product": cfg.name, "Δ": cfg.delta,
    "avg demand (raw)": profiles[p]["demand"].mean(), "max demand (raw)": profiles[p]["demand"].max(),
    "capacity C": cfg.capacity, "Xmax": cfg.x_max, "initial inventory": cfg.initial_inventory,
    "c (unit cost)": cfg.unit_cost[0], "h = 0.05c": cfg.holding_cost[0], "p = 2c": cfg.shortage_cost[0],
    "inventory levels": cfg.capacity // cfg.delta + 1,
} for p, cfg in configs.items()]).set_index("product")
display(config_table.style.format(precision=2))
for p, cfg in configs.items():
    print(f"\n{p}: nominal demand by month (rounded) = {cfg.nominal_demand}")
    print("  demand outcomes month 1 (demand, prob):", cfg.demand_outcomes[0])

# %% [markdown]
# ## Task 1 – Custom inventory environment
#
# **MDP formulation.**
# * **State** `s = (i, a)`: month `i ∈ {1,…,12}` and opening inventory `a ∈ {0, Δ, …, C}`. `(13, a)` is terminal with `V = 0`.
# * **Action** `x`: order quantity, a multiple of Δ with `0 ≤ x ≤ min(Xmax, C − a)`. The order arrives immediately.
# * **Transition**: demand `w` is drawn from the month's low/normal/high distribution. Then `y = a + x − w`,
#   leftover `I = max(0, y)`, lost sales `U = max(0, −y)`, and the next state is `(i + 1, I)`.
#   Outcomes that reach the same next state are combined by summing their probabilities and taking
#   probability-weighted expected rewards and costs.
# * **Reward**: `R = −(c_i x + h_i I + p_i U)`, with γ = 1 over the 12-month horizon and no salvage value.
#
# The agent knows the demand distribution of every month but not the realised demand when it orders. It is a finite
# MDP because months, inventory levels and order quantities are all discrete and bounded.

# %%
class InventoryEnv:
    """Finite-horizon single-product inventory MDP."""

    def __init__(self, config: InventoryConfig, seed=None):
        self.cfg = config
        self.levels = np.arange(0, config.capacity + 1, config.delta)
        self.rng = np.random.default_rng(seed)
        self.state = None

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.state = (1, self.cfg.initial_inventory)
        return self.state

    def is_terminal(self, state):
        return state[0] > self.cfg.horizon

    def get_valid_actions(self, state):
        month, a = state
        if self.is_terminal(state):
            return []
        upper = min(self.cfg.x_max, self.cfg.capacity - a)
        return list(range(0, upper + 1, self.cfg.delta))

    def outcome(self, state, action, w):
        """Cost breakdown and next state for one realised demand w."""
        month, a = state
        i = month - 1
        y = a + action - w
        leftover, unmet = max(0, y), max(0, -y)
        purchase = self.cfg.unit_cost[i] * action
        holding = self.cfg.holding_cost[i] * leftover
        shortage = self.cfg.shortage_cost[i] * unmet
        return {"demand": w, "next_state": (month + 1, leftover), "reward": -(purchase + holding + shortage),
                "purchase": purchase, "holding": holding, "shortage": shortage,
                "fulfilled": min(w, a + action), "unmet": unmet, "done": month + 1 > self.cfg.horizon}

    def model(self, state, action):
        """Return transitions grouped by next state, with conditional expected rewards and costs."""
        if action not in self.get_valid_actions(state):
            raise ValueError(f"Infeasible action {action} in state {state}")
        merged = {}
        weighted_fields = ("demand", "reward", "purchase", "holding", "shortage", "fulfilled", "unmet")
        for w, prob in self.cfg.demand_outcomes[state[0] - 1]:
            outcome = self.outcome(state, action, w)
            next_state = outcome["next_state"]
            if next_state not in merged:
                merged[next_state] = {
                    "probability": 0.0,
                    "outcome": {key: 0.0 for key in weighted_fields},
                    "next_state": next_state,
                    "done": outcome["done"],
                }
            transition = merged[next_state]
            transition["probability"] += prob
            for key in weighted_fields:
                transition["outcome"][key] += prob * outcome[key]

        transitions = []
        for transition in merged.values():
            probability = transition["probability"]
            outcome = {key: value / probability for key, value in transition["outcome"].items()}
            outcome["next_state"] = transition["next_state"]
            outcome["done"] = transition["done"]
            transitions.append((probability, outcome))
        return transitions

    def step(self, action, demand=None):
        """Advance one month. `demand` can be passed in to replay a fixed trajectory."""
        if self.is_terminal(self.state):
            raise RuntimeError("Episode finished; call reset().")
        if action not in self.get_valid_actions(self.state):
            raise ValueError(f"Infeasible action {action} in state {self.state}")
        if demand is None:
            outcomes = self.cfg.demand_outcomes[self.state[0] - 1]
            demand = outcomes[self.rng.choice(len(outcomes), p=[p for _, p in outcomes])][0]
        info = self.outcome(self.state, action, demand)
        self.state = info["next_state"]
        return self.state, info["reward"], info["done"], info

# %% [markdown]
# ### Hand-worked checks
# **Example 1 – the worked example in the brief.** a = 50, x = 80, C = 200, c = 100, h = 5, p = 200. With nominal
# demand 120 and Δ = 10, the outcomes are 0.8 × 120 = 96 → 100, 120, and 1.2 × 120 = 144 → 140, with probabilities
# 0.2/0.6/0.2.
#
# | w | next a′ | U | cost |
# |---|---|---|---|
# | 100 | 30 | 0 | 100·80 + 5·30 = 8,150 |
# | 120 | 10 | 0 | 8,000 + 50 = 8,050 |
# | 140 | 0 | 10 | 8,000 + 200·10 = 10,000 |
#
# Expected reward = −(0.2·8150 + 0.6·8050 + 0.2·10000) = **−8,460**.
#
# **Example 2 – nothing in stock, order nothing** (first selected product, month 1, state (1, 0), x = 0). All demand
# is lost, so cost = p·w for each outcome.
#
# **Example 3 – merging identical outcomes and the capacity limit.** With d = 10 and Δ = 10, both 8 and 12 round
# to 10, so the three scenarios collapse to one demand outcome with probability 1.0. Distinct demands can also
# lead to the same next state when inventory is exhausted; the model combines those transitions. At a = C the
# only feasible order is 0.

# %%
def expected_reward(env, state, action):
    return sum(prob * o["reward"] for prob, o in env.model(state, action))


# Example 1
ex1 = InventoryConfig(name="brief example", delta=10, capacity=200, x_max=80, initial_inventory=50,
                      nominal_demand=[120] * 12, unit_cost=[100] * 12, holding_cost=[5] * 12, shortage_cost=[200] * 12,
                      demand_outcomes=[demand_distribution(120, 10)] * 12)
env1 = InventoryEnv(ex1)
rows = [{"w": o["demand"], "prob": p, "next a'": o["next_state"][1], "unmet": o["unmet"], "cost": -o["reward"]}
        for p, o in env1.model((1, 50), 80)]
display(pd.DataFrame(rows))
er1 = expected_reward(env1, (1, 50), 80)
print("Example 1 expected reward:", er1)
assert [r["cost"] for r in rows] == [8150, 8050, 10000] and abs(er1 + 8460) < 1e-9

# Example 2
cfg0 = configs[selected[0]]
env2 = InventoryEnv(cfg0)
hand2 = -sum(prob * cfg0.shortage_cost[0] * w for w, prob in cfg0.demand_outcomes[0])
er2 = expected_reward(env2, (1, 0), 0)
transitions2 = env2.model((1, 0), 0)
print(f"Example 2 ({cfg0.name}): outcomes {cfg0.demand_outcomes[0]}, p = {cfg0.shortage_cost[0]:.2f}"
      f" -> hand {hand2:,.2f}, model {er2:,.2f}")
assert abs(er2 - hand2) < 1e-6
assert len(transitions2) == 1 and transitions2[0][0] == 1.0
print("Example 2 merged transitions:", len(transitions2), "| probability:", transitions2[0][0],
      "| conditional expected reward:", f"{transitions2[0][1]['reward']:,.2f}")

# Example 3
print("Example 3 outcomes for d = 10, Δ = 10:", demand_distribution(10, 10))
assert demand_distribution(10, 10) == [(10, 1.0)]
print(f"Feasible actions at full capacity (1, {cfg0.capacity}):", env2.get_valid_actions((1, cfg0.capacity)))
assert env2.get_valid_actions((1, cfg0.capacity)) == [0]
print(f"Feasible actions at (1, 0): {env2.get_valid_actions((1, 0))} (limited by Xmax = {cfg0.x_max})")

# Episode run with step() to check termination
env2.reset(seed=G)
total, done, steps = 0.0, False, 0
while not done:
    _, r, done, _ = env2.step(env2.get_valid_actions(env2.state)[-1])
    total += r
    steps += 1
print(f"Episode ordering Xmax every month: {steps} steps, total reward {total:,.2f}, final state {env2.state}")
assert steps == 12 and env2.is_terminal(env2.state)
print("All hand-worked checks passed.")

# %% [markdown]
# ## Precomputed model tables
# Both algorithms need `Σ_w P(w|i)[r + γV(i+1, a′)]` many times. We call `env.model` once for every feasible
# (state, action) and store the result. `Q_table(V)` then computes action values for all states at once.
# Inventory and action levels are indexed by `level / Δ`, and infeasible actions get −∞.

# %%
class TabularModel:
    def __init__(self, env):
        self.env = env
        cfg = env.cfg
        self.nA_levels = len(env.levels)
        self.actions = np.arange(0, cfg.x_max + 1, cfg.delta)
        T, S, A = cfg.horizon, self.nA_levels, len(self.actions)
        n_out = max(len(o) for o in cfg.demand_outcomes)
        self.prob = np.zeros((T, S, A, n_out))
        self.reward = np.zeros((T, S, A, n_out))
        self.next_idx = np.zeros((T, S, A, n_out), dtype=int)
        self.feasible = np.zeros((T, S, A), dtype=bool)
        for i in range(T):
            for s, a in enumerate(env.levels):
                for j, x in enumerate(env.get_valid_actions((i + 1, int(a)))):
                    self.feasible[i, s, j] = True
                    for k, (p, o) in enumerate(env.model((i + 1, int(a)), x)):
                        self.prob[i, s, j, k] = p
                        self.reward[i, s, j, k] = o["reward"]
                        self.next_idx[i, s, j, k] = o["next_state"][1] // cfg.delta
        self.n_state_actions = int(self.feasible.sum())

    def q_values(self, V):
        """V has shape (13, S) with V[12] = terminal = 0. Returns Q with shape (12, S, A)."""
        months = np.arange(self.prob.shape[0])[:, None, None, None]
        future = V[months + 1, self.next_idx]          # V(i+1, a') for every outcome
        Q = (self.prob * (self.reward + GAMMA * future)).sum(axis=3)
        return np.where(self.feasible, Q, -np.inf)

    def policy_values(self, V, policy_idx):
        """Bellman expectation backup for a fixed policy: only the chosen action is evaluated."""
        sel = policy_idx[..., None, None]
        prob = np.take_along_axis(self.prob, sel, axis=2)[:, :, 0]
        reward = np.take_along_axis(self.reward, sel, axis=2)[:, :, 0]
        nxt = np.take_along_axis(self.next_idx, sel, axis=2)[:, :, 0]
        months = np.arange(prob.shape[0])[:, None, None]
        return (prob * (reward + GAMMA * V[months + 1, nxt])).sum(axis=2)


def greedy_action(Q, tol=1e-9):
    """Argmax with consistent tie-breaking: the smallest order quantity among (near-)equal best actions."""
    best = Q.max(axis=-1, keepdims=True)
    return np.argmax(Q >= best - tol, axis=-1)

# %% [markdown]
# ## Task 2A – Value Iteration
# Start with V = 0 everywhere and apply synchronous Bellman optimality updates to all non-terminal states. Each sweep
# computes the new V from the previous one. Terminal values stay 0, and we stop when the largest change is below θ.

# %%
def value_iteration(model, theta=THETA, verbose=False):
    T, S = model.prob.shape[:2]
    V = np.zeros((T + 1, S))
    sweeps, history = 0, []
    t0 = time.perf_counter()
    while True:
        V_new = V.copy()
        V_new[:T] = model.q_values(V).max(axis=2)
        change = np.abs(V_new - V).max()
        V, sweeps = V_new, sweeps + 1
        history.append(change)
        if verbose:
            print(f"  sweep {sweeps:>2}: max |ΔV| = {change:,.4f}")
        if change < theta:
            break
    runtime = time.perf_counter() - t0
    policy_idx = greedy_action(model.q_values(V))
    return {"V": V, "policy": model.actions[policy_idx], "sweeps": sweeps, "final_change": change,
            "runtime": runtime, "history": history, "backups": sweeps * model.n_state_actions}

# %% [markdown]
# ## Task 2B – Policy Iteration
# The initial policy is "order nothing" in every state, which is always feasible. Policy evaluation uses
# synchronous sweeps until the change is below θ. Improvement is greedy with the same tie-breaking as VI, and we
# repeat until the policy stops changing.

# %%
def policy_iteration(model, theta=THETA, verbose=False):
    T, S, A = model.feasible.shape
    policy_idx = np.zeros((T, S), dtype=int)      # x = 0
    V = np.zeros((T + 1, S))
    eval_sweeps, improvements, sweep_log, eval_history = 0, 0, [], []
    t0 = time.perf_counter()
    while True:
        # Policy evaluation
        n = 0
        while True:
            V_new = V.copy()
            V_new[:T] = model.policy_values(V, policy_idx)
            change = np.abs(V_new - V).max()
            V, n = V_new, n + 1
            eval_history.append(change)
            if change < theta:
                break
        eval_sweeps += n
        # Policy improvement
        new_policy = greedy_action(model.q_values(V))
        changed = int((new_policy != policy_idx).sum())
        improvements += 1
        sweep_log.append((improvements, n, changed, V[0].max()))
        if verbose:
            print(f"  improvement {improvements}: {n} evaluation sweeps, {changed} states changed action")
        policy_idx = new_policy
        if changed == 0:
            break
    runtime = time.perf_counter() - t0
    return {"V": V, "policy": model.actions[policy_idx], "improvements": improvements, "eval_sweeps": eval_sweeps,
            "runtime": runtime, "log": sweep_log, "eval_history": eval_history,
            "backups": eval_sweeps * T * S + improvements * model.n_state_actions}

# %%
envs, models, vi, pi = {}, {}, {}, {}
for p in selected:
    envs[p] = InventoryEnv(configs[p])
    models[p] = TabularModel(envs[p])
    print(f"\n=== {p} ===  states = {12 * models[p].nA_levels} non-terminal, feasible state-actions = {models[p].n_state_actions}")
    print("Value Iteration:")
    vi[p] = value_iteration(models[p], verbose=True)
    print(f"  -> {vi[p]['sweeps']} sweeps, final change {vi[p]['final_change']:.2e}, runtime {vi[p]['runtime'] * 1000:.2f} ms")
    print("Policy Iteration:")
    pi[p] = policy_iteration(models[p], verbose=True)
    print(f"  -> {pi[p]['improvements']} improvements, {pi[p]['eval_sweeps']} evaluation sweeps, runtime {pi[p]['runtime'] * 1000:.2f} ms")
    s0 = configs[p].initial_inventory // configs[p].delta
    same_policy = np.array_equal(vi[p]["policy"], pi[p]["policy"])
    max_v_diff = np.abs(vi[p]["V"] - pi[p]["V"]).max()
    print(f"  V*(1, {configs[p].initial_inventory}): VI = {vi[p]['V'][0, s0]:,.2f}, PI = {pi[p]['V'][0, s0]:,.2f}; "
          f"max |V_VI − V_PI| = {max_v_diff:.2e}; identical policies: {same_policy}")

# %% [markdown]
# ### VI and PI convergence
# The plot shows the maximum value change on each synchronous sweep. PI's evaluation trace contains consecutive
# evaluation sweeps across its policy-improvement steps; the dashed line marks the stopping tolerance.

# %%
fig, axes = plt.subplots(1, len(selected), figsize=(5 * len(selected), 4), squeeze=False)
for ax, product in zip(axes[0], selected):
    vi_changes = np.asarray(vi[product]["history"])
    pi_changes = np.asarray(pi[product]["eval_history"])
    plot_floor = THETA / 100
    ax.semilogy(np.arange(1, len(vi_changes) + 1), np.maximum(vi_changes, plot_floor),
                marker="o", label="Value Iteration")
    ax.semilogy(np.arange(1, len(pi_changes) + 1), np.maximum(pi_changes, plot_floor),
                marker="s", label="Policy Iteration evaluation")
    ax.axhline(THETA, color="black", linestyle="--", linewidth=1, label="θ = 0.001")
    ax.set(title=product, xlabel="Synchronous sweep", ylabel="Maximum value change")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
fig.suptitle("Dynamic programming convergence by product")
fig.tight_layout()
plt.savefig(FIG_DIR / "convergence_dp.png", dpi=130)
plt.show()

# %% [markdown]
# ### Optimal value function and ordering policy
# Rows are months 1–12 and columns are opening inventory levels. The VI and PI tables are identical (checked above),
# so we show the VI result. A few inventory columns are shown here; the heatmaps in Task 3 show all of them.

# %%
def month_by_inventory(arr, levels, cols):
    return pd.DataFrame(arr[:12, cols], index=pd.RangeIndex(1, 13, name="month"), columns=[f"a={levels[c]}" for c in cols])


for p in selected:
    levels = envs[p].levels
    cols = list(range(0, len(levels), max(1, len(levels) // 8)))
    print(f"\n{p}: optimal order quantity x*(i, a)")
    display(month_by_inventory(vi[p]["policy"], levels, cols))
    print(f"{p}: optimal value V*(i, a)")
    display(month_by_inventory(vi[p]["V"], levels, cols).round(0))

# %% [markdown]
# ## Task 3 – Policy visualisation and evaluation

# %%
for p in selected:
    cfg = configs[p]
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8))
    extent = [-cfg.delta / 2, cfg.capacity + cfg.delta / 2, 12.5, 0.5]
    im0 = axes[0].imshow(vi[p]["policy"], aspect="auto", cmap="viridis", extent=extent)
    axes[0].set(title=f"{p}: optimal order quantity", xlabel="Opening inventory a", ylabel="Month i")
    fig.colorbar(im0, ax=axes[0], label="units ordered")
    im1 = axes[1].imshow(vi[p]["V"][:12], aspect="auto", cmap="magma", extent=extent)
    axes[1].set(title=f"{p}: optimal value V*(i, a)", xlabel="Opening inventory a", ylabel="Month i")
    fig.colorbar(im1, ax=axes[1], label="expected reward to go (−cost)")
    for ax in axes:
        ax.set_yticks(range(1, 13))
        ax.axvline(cfg.initial_inventory, color="white", ls="--", lw=1)
    plt.tight_layout()
    plt.savefig(FIG_DIR / f"heatmap_{p.replace(' ', '_').replace('/', '-')}.png", dpi=130)
    plt.show()

# %% [markdown]
# ### Simulation over 100 shared demand trajectories
# For each product we draw 100 twelve-month demand paths once, with seed G, and replay the same paths for the VI
# and PI policies. Fulfilment % = total fulfilled units / total demand × 100, pooled over all trajectories.

# %%
def sample_demand_paths(cfg, n=N_SIM, seed=SIM_SEED):
    rng = np.random.default_rng(seed)
    paths = np.zeros((n, cfg.horizon), dtype=int)
    for i, outcomes in enumerate(cfg.demand_outcomes):
        values = np.array([w for w, _ in outcomes])
        probs = np.array([q for _, q in outcomes])
        paths[:, i] = rng.choice(values, size=n, p=probs)
    return paths


def simulate(env, policy, paths):
    rows = []
    for path in paths:
        state = env.reset()
        tot = {"purchase": 0.0, "holding": 0.0, "shortage": 0.0, "unmet": 0, "fulfilled": 0, "demand": 0}
        for w in path:
            x = int(policy[state[0] - 1, state[1] // env.cfg.delta])
            state, _, done, info = env.step(x, demand=int(w))
            for k in ("purchase", "holding", "shortage", "unmet", "fulfilled"):
                tot[k] += info[k]
            tot["demand"] += int(w)
        tot["total"] = tot["purchase"] + tot["holding"] + tot["shortage"]
        rows.append(tot)
    df = pd.DataFrame(rows)
    fulfil = 100 * df["fulfilled"].sum() / df["demand"].sum() if df["demand"].sum() > 0 else "N/A"
    return {"mean purchasing cost": df["purchase"].mean(), "mean holding cost": df["holding"].mean(),
            "mean shortage cost": df["shortage"].mean(), "mean total cost": df["total"].mean(),
            "mean unmet demand": df["unmet"].mean(), "demand fulfilment %": fulfil}, df


zero_demand_paths = np.zeros((1, configs[selected[0]].horizon), dtype=int)
zero_demand_fulfilment = simulate(
    envs[selected[0]], vi[selected[0]]["policy"], zero_demand_paths
)[0]["demand fulfilment %"]
assert zero_demand_fulfilment == "N/A"
print("Zero-demand fulfilment:", zero_demand_fulfilment)


paths, sim = {}, {}
for p in selected:
    paths[p] = sample_demand_paths(configs[p])
    sim[p] = {"VI": simulate(envs[p], vi[p]["policy"], paths[p]),
              "PI": simulate(envs[p], pi[p]["policy"], paths[p])}
    print(f"\n{p}: first 3 demand paths\n{paths[p][:3]}")
    table = pd.DataFrame({alg: res[0] for alg, res in sim[p].items()})
    display(table.style.format(lambda value: "N/A" if value == "N/A" else f"{value:,.2f}"))

# %%
# Typical trajectory under the optimal policy (first simulated path) to make the ordering pattern concrete.
for p in selected:
    env, pol = envs[p], vi[p]["policy"]
    state, rows = env.reset(), []
    for w in paths[p][0]:
        x = int(pol[state[0] - 1, state[1] // env.cfg.delta])
        nxt, r, _, info = env.step(x, demand=int(w))
        rows.append({"month": state[0], "opening a": state[1], "order x": x, "demand w": int(w),
                     "closing I": info["next_state"][1], "unmet U": info["unmet"], "cost": -r})
        state = nxt
    print(f"\n{p}: trajectory 1 under the optimal policy")
    display(pd.DataFrame(rows).set_index("month").style.format({"cost": "{:,.2f}"}))

# %% [markdown]
# ## Task 4 – Comparative analysis and scalability

# A single run takes only a few milliseconds and is noisy, so execution time is the median of 20 repeats.

# %%
REPEATS = 20
median_ms = {p: {"VI": 1000 * np.median([value_iteration(models[p])["runtime"] for _ in range(REPEATS)]),
                 "PI": 1000 * np.median([policy_iteration(models[p])["runtime"] for _ in range(REPEATS)])}
             for p in selected}

comparison = {}
for p in selected:
    s0 = configs[p].initial_inventory // configs[p].delta
    comparison[p] = pd.DataFrame({
        "VI": [vi[p]["sweeps"], median_ms[p]["VI"], vi[p]["backups"], vi[p]["V"][0, s0],
               sim[p]["VI"][0]["mean total cost"], sim[p]["VI"][0]["mean unmet demand"], sim[p]["VI"][0]["demand fulfilment %"]],
        "PI": [pi[p]["eval_sweeps"], median_ms[p]["PI"], pi[p]["backups"], pi[p]["V"][0, s0],
               sim[p]["PI"][0]["mean total cost"], sim[p]["PI"][0]["mean unmet demand"], sim[p]["PI"][0]["demand fulfilment %"]],
    }, index=["Bellman update sweeps", "Execution time (ms, median)", "State-action backups", "Optimal initial-state value",
              "Mean total cost", "Mean unmet demand", "Demand fulfilment %"])
    print(f"\n{p}  (PI: {pi[p]['improvements']} policy improvements; sweeps = evaluation sweeps)")
    display(comparison[p].style.format("{:,.2f}"))
pd.concat(comparison, names=["product", "metric"]).to_csv("dp_comparison.csv")

# %% [markdown]
# ### Effect of reducing Δ
# Using the first product, we rebuild the MDP with smaller steps. The rounded parameters change slightly with Δ, so
# the values are not exactly comparable, but the growth in problem size is the main point.

# %%
p_delta = selected[0]
rows = []
for d in [10, 5, 2, 1]:
    cfg_d = build_config(p_delta, profiles[p_delta], delta=d)
    model_d = TabularModel(InventoryEnv(cfg_d))
    res_d = value_iteration(model_d)
    rows.append({"Δ": cfg_d.delta, "C": cfg_d.capacity, "Xmax": cfg_d.x_max,
                 "non-terminal states": 12 * model_d.nA_levels, "feasible state-actions": model_d.n_state_actions,
                 "VI sweeps": res_d["sweeps"], "VI runtime (ms)": res_d["runtime"] * 1000,
                 "V*(1, a0)": res_d["V"][0, cfg_d.initial_inventory // cfg_d.delta]})
delta_table = pd.DataFrame(rows).set_index("Δ")
display(delta_table.style.format({"VI runtime (ms)": "{:.2f}", "V*(1, a0)": "{:,.0f}"}))

# %% [markdown]
# ### Shortage penalty increased to 5 × purchase cost
# We re-solve the first product with VI using p = 5c instead of 2c, and compare the policy and simulated
# performance on the same 100 demand paths.

# %%
p_short = selected[0]
cfg5 = build_config(p_short, profiles[p_short], shortage_multiplier=5.0)
env5 = InventoryEnv(cfg5)
vi5 = value_iteration(TabularModel(env5))
changed = vi5["policy"] != vi[p_short]["policy"]
print(f"{p_short}: states whose optimal order changed: {changed.sum()} of {changed.size}")
print("Mean order change in changed states (units):", (vi5["policy"] - vi[p_short]["policy"])[changed].mean() if changed.any() else 0)
sim5 = simulate(env5, vi5["policy"], paths[p_short])[0]
base_on_5 = simulate(env5, vi[p_short]["policy"], paths[p_short])[0]
display(pd.DataFrame({"p = 2c policy (costed with p = 5c)": base_on_5, "p = 5c optimal policy": sim5}).style.format("{:,.2f}"))

fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
extent = [-cfg5.delta / 2, cfg5.capacity + cfg5.delta / 2, 12.5, 0.5]
for ax, arr, title in [(axes[0], vi[p_short]["policy"], "p = 2c"), (axes[1], vi5["policy"], "p = 5c"),
                       (axes[2], vi5["policy"] - vi[p_short]["policy"], "difference (5c − 2c)")]:
    im = ax.imshow(arr, aspect="auto", cmap="viridis" if "diff" not in title else "coolwarm", extent=extent)
    ax.set(title=f"{p_short}: order quantity, {title}", xlabel="Opening inventory a", ylabel="Month i")
    ax.set_yticks(range(1, 13))
    fig.colorbar(im, ax=ax)
plt.tight_layout()
plt.savefig(FIG_DIR / "shortage_penalty_5c.png", dpi=130)
plt.show()

# %% [markdown]
# ## Discussion
#
# ### Ordering patterns (Task 3)
# All three policies look like an order-up-to (base-stock) rule: in month i, if inventory a is below some level S_i,
# order enough to reach S_i, but never more than Xmax. For EVGA the levels are 230 (= C) in months 1–8, 220 in month 9,
# 190 in month 10, 160 in month 11 and 110 in month 12. ATI and Intel follow the same shape (ATI fills to C = 250 until
# month 9 and drops to 130 in month 12; Intel fills to C = 90 until month 10 and drops to 50 in month 12).
#
# The reason is the cost structure. Holding a unit for a month costs only 0.05c, while a lost sale costs 2c, so
# carrying extra stock is cheap insurance and the policy wants as much stock as it can hold. Near the end that
# changes, because nothing is worth anything after month 12. In month 12 the last unit is only worth buying if it
# is more likely than not to sell. With demands of 90/110/130 at probabilities 0.2/0.6/0.2, the 110th unit sells
# with probability 0.8, which is worth it (saves 1.6c for a cost of c). The 120th sells with probability 0.2, which
# is not (0.4c saved for c spent), so S_12 = 110, the middle demand. Months 9–11 taper because stock left over then
# can still be sold later, but only for a few more months.
#
# In practice most of the heatmap is never visited. Xmax is below average demand for every product (80 vs ~110,
# 90 vs 130, 30 vs 50), so inventory never builds up. Starting from a0 the opening stock after month 1 is at most
# about 50, and from month 2–3 it is usually 0. Every simulated trajectory therefore orders Xmax every month. The
# fulfilment we get (77.2%, 73.7%, 63.8%) is exactly 12·Xmax + a0 divided by total demand, which is the best any
# policy could do. Shortages here are a result of the order limit, not of a bad policy. Because the missing months
# were filled with the mean of the observed months, demand is almost flat across the year, so there are no
# seasonal peaks for the policy to prepare for.
#
# ### Task 4 questions
# **Do VI and PI give the same optimal values? Can different policies have the same value?**
# Yes. For all three products the VI and PI value functions agree exactly (max difference 0), the policies are
# identical, and so are the simulated costs. Both solve the same Bellman optimality equation on a finite horizon, and
# both stop once the backups no longer change anything. Different policies can certainly share the optimal value.
# One case is ties: if two order quantities have the same Q value, either one is optimal. We break ties towards the
# smaller order, although for these products there turned out to be no exact ties. The more relevant case here is
# unreachable states. As explained above, any policy that orders Xmax at low inventory achieves V*(1, a0), whatever
# it does at the high-inventory states that can never be reached. The 5c experiment below is an example of a change
# that only affects such states.
#
# **Which converges faster?**
# Counted in sweeps, VI needs 13 for every product: 12 to push values back from the terminal month, plus one to
# confirm that nothing changed. PI needs 28–34 evaluation sweeps spread over 3 improvement steps. Counted in work,
# the picture flips: an evaluation sweep only evaluates the action the policy picks, whereas a VI sweep evaluates
# every feasible action. PI therefore did fewer backups (e.g. 16,272 vs 28,080 for EVGA). In wall-clock time, VI was
# still faster in our runs (about 1.5–4× depending on the product), since each sweep has a fixed numpy overhead and PI has more of them. Both finish
# in under 2 ms, so on a problem this small the difference does not matter much. With a finite horizon, VI is the
# more natural choice: it is basically backward induction, and it converges in H + 1 sweeps regardless of θ.
#
# **Effect of reducing Δ.**
# The number of inventory levels grows as C/Δ and the number of order options as Xmax/Δ, so the number of
# state-action pairs grows roughly as 1/Δ². In the table, going from Δ = 10 to Δ = 1 increases states from 288 to 2,868
# (×10) and state-action pairs from 2,160 to 204,624 (×95). VI runtime grew from about 1 ms to about 100 ms. The
# number of sweeps stays at 13 because it depends on the horizon, not on Δ. The values change a little with Δ (between −380k
# and −393k), mainly because C, Xmax and the rounded demands change with the grid, not because Δ = 10 is badly wrong.
#
# **Shortage penalty 5c.**
# With p = 5c for EVGA, 17 of 288 states change, all at high inventory in months 9 and 10. The order-up-to level
# rises from 220 to 230 in month 9 and from 190 to 210 in month 10 (about 14 more units on average in the changed
# states). A lost sale now costs much more, so it is worth carrying extra stock into the last few months, even
# though some of it may end up unsold. Month 12 does not change. The demand outcomes are 20 units apart, so the
# unit above 110 still sells only with probability 0.2, and 0.2 × 5c = c just equals its purchase cost before
# holding cost is added. Month 11 does not change either. On the simulated paths nothing changes: the reachable states already order
# Xmax, so purchases, holding and unmet demand are identical. Only the shortage cost scales up, from 145k to
# 363k. The penalty affects the policy, but in this product the binding constraint is Xmax, not the cost
# trade-off.
#
# **Shared warehouse capacity or budget.**
# Here each product is an independent MDP with about 10–26 inventory levels. If the three products shared a
# warehouse, the state would have to be (i, a1, a2, a3), because the space left for one product depends on the
# others. That gives 24 × 26 × 10 = 6,240 inventory combinations per month instead of 24 + 26 + 10 = 60. The joint
# action (x1, x2, x3) has up to 9 × 10 × 4 = 360 combinations, and with three demands each having 3 outcomes there
# are 27 joint outcomes per backup. A purchasing budget couples the actions in the same way. If the budget is
# annual, the remaining budget becomes another state variable. The size grows exponentially with the number of
# products: this is the curse of dimensionality. With 20 products, exact DP would not be feasible, and we would need
# approximations (decomposition with Lagrange multipliers on the shared constraint, function approximation, or
# sampling-based RL).
#
# **Why does DP need a known model?**
# Every VI or PI backup computes an expectation Σ_w P(w | i)[r + V(i+1, a′)]. That requires knowing, for every state
# and action, the probability of each demand outcome and the cost it produces. DP never interacts with the
# environment; it just sweeps over the model. Here we built the model ourselves from the brief's three-point demand
# distribution around the monthly average, so the policy is only as good as that estimate. With 400 order lines and
# mostly one order per product, the estimate is rough. If the model were unknown, we would need methods that learn
# from sampled transitions instead, such as Monte Carlo, TD or Q-learning, which trade the exact expectation for
# many noisy samples.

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
