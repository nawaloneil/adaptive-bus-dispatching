"""
Adaptive Bus Dispatching Simulation
===================================

Discrete-time simulation comparing a fixed-headway bus schedule against an
adaptive, queue-driven (closed-loop) schedule under time-varying stochastic
demand.

This script is packaged from the original Jupyter notebook
(CEE_4800_Project.ipynb) so the analysis runs end to end from the command line
and writes its figures to ./figures. The simulation logic is unchanged; only
the plotting was switched from interactive display to saved PNGs and a small
helper was added.

Run:
    python simulation.py

Outputs:
    figures/*.png        individual and comparison plots
    summary_metrics.csv  the headline fixed-vs-adaptive comparison table

CEE 4800: Engineering Smart Cities, Cornell University (Spring 2026)
Authors: Catherine Orders and Nawal O'Neil
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # headless backend so the script runs without a display
import matplotlib.pyplot as plt

FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)


def _save(name):
    """Save the current figure to the figures directory and close it."""
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, name), dpi=150, bbox_inches="tight")
    plt.close()


# ----------------------------------------------------------------------------
# 1. Simulation inputs
# ----------------------------------------------------------------------------

total_time = 300        # total simulation time in minutes
dt = 1                  # time step in minutes
n_stops = 5             # number of bus stops
travel_time = 10        # travel time between consecutive stops in minutes
bus_capacity = 50       # passengers per bus

# Fixed schedule
fixed_headway = 10      # dispatch every 10 minutes, regardless of demand

# Adaptive schedule headways and queue thresholds
h_min = 5               # used when the system is busy
h0 = 10                 # used under normal demand
h_max = 15              # used when the system is quiet
T1 = 25                 # queue threshold: below this -> h_max
T2 = 50                 # queue threshold: above this -> h_min

# Demand
base_rates = np.array([1.2, 1.0, 0.8, 0.9, 0.7])   # baseline arrivals/min per stop
if len(base_rates) != n_stops:
    raise ValueError("base_rates must have exactly one value for each stop.")
noise_std = 0.1         # stochastic variation in arrivals

# Fixed random seed for repeatable results
seed = 1
np.random.seed(seed)

print("Simulation Inputs")
print(f"  Total time:        {total_time} min")
print(f"  Stops:             {n_stops}")
print(f"  Travel time:       {travel_time} min")
print(f"  Bus capacity:      {bus_capacity}")
print(f"  Fixed headway:     {fixed_headway} min")
print(f"  Adaptive headways: {h_min}/{h0}/{h_max} min  (T1={T1}, T2={T2})")
print(f"  Base arrival rates:{base_rates}")
print()


# ----------------------------------------------------------------------------
# 2. Passenger demand model
#    lambda_i(t) = alpha_i * g(t) * (1 + epsilon),  arrivals ~ Poisson(lambda_i)
# ----------------------------------------------------------------------------

def time_of_day_multiplier(t):
    """Peak (60-150 min), shoulder (150-240 min), off-peak otherwise."""
    if 60 <= t < 150:
        return 2.5
    elif 150 <= t < 240:
        return 1.5
    else:
        return 1.0


def generate_arrivals(t):
    """Stochastic passenger arrivals at each stop for time step t."""
    g_t = time_of_day_multiplier(t)
    arrivals = []
    for alpha_i in base_rates:
        epsilon = np.random.normal(0, noise_std)
        lambda_i = max(alpha_i * g_t * (1 + epsilon), 0)
        arrivals.append(np.random.poisson(lambda_i))
    return np.array(arrivals)


demand_multiplier_history = []
arrival_history = []
for t in range(total_time):
    demand_multiplier_history.append(time_of_day_multiplier(t))
    arrival_history.append(generate_arrivals(t))
arrival_history = np.array(arrival_history)
total_arrivals_over_time = arrival_history.sum(axis=1)

print(f"Passengers generated: {total_arrivals_over_time.sum()}")
print()

# Plot: demand multiplier over time
plt.figure(figsize=(10, 4))
plt.plot(range(total_time), demand_multiplier_history)
plt.xlabel("Time (minutes)")
plt.ylabel("Demand Multiplier g(t)")
plt.title("Time-of-Day Demand Multiplier")
plt.grid(True)
_save("01_demand_multiplier.png")

# Plot: total passenger arrivals over time
plt.figure(figsize=(10, 4))
plt.plot(range(total_time), total_arrivals_over_time)
plt.xlabel("Time (minutes)")
plt.ylabel("Passenger Arrivals per Minute")
plt.title("Total Passenger Arrivals Over Time")
plt.grid(True)
_save("02_arrivals.png")


# ----------------------------------------------------------------------------
# 3. Simulation core (shared by the fixed and adaptive runs)
# ----------------------------------------------------------------------------

def run_schedule(schedule_type):
    """
    Run the discrete-time simulation for one scheduling strategy.

    schedule_type : "fixed"    -> dispatch every `fixed_headway` minutes
                    "adaptive" -> dispatch when the live total queue calls for it

    Returns a dict of per-minute histories and final summary metrics.
    """
    queues = [[] for _ in range(n_stops)]   # each queue holds passenger arrival times
    buses = []

    total_wait_time = 0
    total_boarded = 0
    total_left_behind = 0

    total_queue_history = []
    active_buses_history = []
    avg_occupancy_history = []
    left_behind_history = []
    boarded_history = []
    headway_history = []
    dispatch_history = []

    next_dispatch_time = 0   # used by the adaptive rule

    for t in range(total_time):
        # Passengers arrive and join their stop's queue
        for stop in range(n_stops):
            for _ in range(arrival_history[t, stop]):
                queues[stop].append(t)

        total_queue_now = sum(len(q) for q in queues)

        # --- dispatch decision ---
        dispatched = 0
        chosen_headway = headway_history[-1] if headway_history else h_max

        if schedule_type == "fixed":
            if t % fixed_headway == 0:
                dispatched = 1
        elif schedule_type == "adaptive":
            if t >= next_dispatch_time:
                dispatched = 1
                # closed-loop rule: shorter headway when the queue is large
                if total_queue_now < T1:
                    chosen_headway = h_max
                elif total_queue_now < T2:
                    chosen_headway = h0
                else:
                    chosen_headway = h_min
                next_dispatch_time = t + chosen_headway
        else:
            raise ValueError("schedule_type must be 'fixed' or 'adaptive'")

        if dispatched:
            buses.append({
                "current_stop": 0,
                "next_arrival_time": t,
                "completed": False,
                "onboard": 0,
            })

        dispatch_history.append(dispatched)
        headway_history.append(chosen_headway)

        # --- move buses and board passengers ---
        boarded_this_step = 0
        left_behind_this_step = 0
        for bus in buses:
            if bus["completed"] or t != bus["next_arrival_time"]:
                continue

            stop = bus["current_stop"]
            available_space = bus_capacity - bus["onboard"]
            n_waiting = len(queues[stop])
            n_board = min(available_space, n_waiting)

            for _ in range(n_board):
                arrival_time = queues[stop].pop(0)
                total_wait_time += t - arrival_time

            bus["onboard"] += n_board
            total_boarded += n_board
            boarded_this_step += n_board

            left_behind_now = max(n_waiting - n_board, 0)
            left_behind_this_step += left_behind_now
            total_left_behind += left_behind_now

            if stop == n_stops - 1:           # reached the final stop
                bus["onboard"] = 0
                bus["completed"] = True
            else:
                bus["current_stop"] += 1
                bus["next_arrival_time"] = t + travel_time

        # Remove completed buses so the active count reflects buses on the route
        buses = [bus for bus in buses if not bus["completed"]]

        # --- record histories ---
        total_queue_history.append(sum(len(q) for q in queues))
        active_buses_history.append(len(buses))
        occ = [bus["onboard"] / bus_capacity for bus in buses]
        avg_occupancy_history.append(np.mean(occ) if occ else 0)
        left_behind_history.append(left_behind_this_step)
        boarded_history.append(boarded_this_step)

    avg_wait = total_wait_time / total_boarded if total_boarded > 0 else 0
    service_level = total_boarded / total_arrivals_over_time.sum()

    return {
        "total_queue": total_queue_history,
        "active_buses": active_buses_history,
        "occupancy": avg_occupancy_history,
        "left_behind": left_behind_history,
        "boarded": boarded_history,
        "headway": headway_history,
        "dispatch": dispatch_history,
        "avg_wait": avg_wait,
        "max_queue": max(total_queue_history),
        "service_level": service_level,
        "total_left_behind": total_left_behind,
        "avg_occupancy": float(np.mean(avg_occupancy_history)),
        "total_boarded": total_boarded,
        "buses_dispatched": sum(dispatch_history),
    }


fixed = run_schedule("fixed")
adaptive = run_schedule("adaptive")

for name, r in [("Fixed", fixed), ("Adaptive", adaptive)]:
    print(f"{name} schedule")
    print(f"  Buses dispatched:  {r['buses_dispatched']}")
    print(f"  Passengers served: {r['total_boarded']}")
    print(f"  Avg wait time:     {r['avg_wait']:.2f} min")
    print(f"  Max queue:         {r['max_queue']}")
    print(f"  Left-behind events:{r['total_left_behind']}")
    print(f"  Service level:     {r['service_level']:.3f}")
    print()


# ----------------------------------------------------------------------------
# 4. Summary table
# ----------------------------------------------------------------------------

summary_table = pd.DataFrame({
    "Metric": [
        "Average wait time (min)",
        "Maximum queue length",
        "Average bus occupancy ratio",
        "Total left-behind events",
        "Service level",
        "Total passengers served",
    ],
    "Fixed Schedule": [
        round(fixed["avg_wait"], 2), fixed["max_queue"],
        round(fixed["avg_occupancy"], 3), fixed["total_left_behind"],
        round(fixed["service_level"], 3), fixed["total_boarded"],
    ],
    "Adaptive Schedule": [
        round(adaptive["avg_wait"], 2), adaptive["max_queue"],
        round(adaptive["avg_occupancy"], 3), adaptive["total_left_behind"],
        round(adaptive["service_level"], 3), adaptive["total_boarded"],
    ],
})
summary_table.to_csv("summary_metrics.csv", index=False)
print("Summary written to summary_metrics.csv")
print(summary_table.to_string(index=False))


# ----------------------------------------------------------------------------
# 5. Figures
# ----------------------------------------------------------------------------

# Hero figure: total queue length, fixed vs adaptive
plt.figure(figsize=(10, 4))
plt.plot(range(total_time), fixed["total_queue"], label="Fixed Schedule")
plt.plot(range(total_time), adaptive["total_queue"], label="Adaptive Schedule")
plt.xlabel("Time (minutes)")
plt.ylabel("Total Queue Length")
plt.title("Total Queue Length Over Time: Fixed vs Adaptive")
plt.legend()
plt.grid(True)
_save("03_queue_fixed_vs_adaptive.png")

# Occupancy, fixed vs adaptive
plt.figure(figsize=(10, 4))
plt.plot(range(total_time), fixed["occupancy"], label="Fixed Schedule")
plt.plot(range(total_time), adaptive["occupancy"], label="Adaptive Schedule")
plt.xlabel("Time (minutes)")
plt.ylabel("Average Occupancy Ratio")
plt.title("Average Bus Occupancy Ratio Over Time: Fixed vs Adaptive")
plt.ylim(0, 1.05)
plt.legend()
plt.grid(True)
_save("04_occupancy_fixed_vs_adaptive.png")

# Active buses, fixed vs adaptive
plt.figure(figsize=(10, 4))
plt.plot(range(total_time), fixed["active_buses"], label="Fixed Schedule")
plt.plot(range(total_time), adaptive["active_buses"], label="Adaptive Schedule")
plt.xlabel("Time (minutes)")
plt.ylabel("Number of Active Buses")
plt.title("Active Buses Over Time: Fixed vs Adaptive")
plt.legend()
plt.grid(True)
_save("05_active_buses.png")

# Adaptive headway over time (closed-loop behaviour)
plt.figure(figsize=(10, 4))
plt.plot(range(total_time), adaptive["headway"])
plt.xlabel("Time (minutes)")
plt.ylabel("Chosen Headway (minutes)")
plt.title("Adaptive Headway Over Time")
plt.grid(True)
_save("06_adaptive_headway.png")

# Left-behind events over time
plt.figure(figsize=(10, 4))
plt.plot(range(total_time), fixed["left_behind"], label="Fixed Schedule")
plt.plot(range(total_time), adaptive["left_behind"], label="Adaptive Schedule")
plt.xlabel("Time (minutes)")
plt.ylabel("Left-Behind Events")
plt.title("Left-Behind Events Over Time: Fixed vs Adaptive")
plt.legend()
plt.grid(True)
_save("07_left_behind_over_time.png")

# Headline summary: 2x2 bar panel
fig, axes = plt.subplots(2, 2, figsize=(10, 7))
labels = ["Fixed", "Adaptive"]

axes[0, 0].bar(labels, [fixed["avg_wait"], adaptive["avg_wait"]],
               color=["#4C72B0", "#DD8452"])
axes[0, 0].set_title("Average Wait Time (min)")
axes[0, 0].grid(axis="y")

axes[0, 1].bar(labels, [fixed["max_queue"], adaptive["max_queue"]],
               color=["#4C72B0", "#DD8452"])
axes[0, 1].set_title("Maximum Queue Length")
axes[0, 1].grid(axis="y")

axes[1, 0].bar(labels, [fixed["total_left_behind"], adaptive["total_left_behind"]],
               color=["#4C72B0", "#DD8452"])
axes[1, 0].set_title("Total Left-Behind Events")
axes[1, 0].grid(axis="y")

axes[1, 1].bar(labels, [fixed["service_level"], adaptive["service_level"]],
               color=["#4C72B0", "#DD8452"])
axes[1, 1].set_title("Service Level")
axes[1, 1].set_ylim(0, 1.05)
axes[1, 1].grid(axis="y")

fig.suptitle("Fixed vs Adaptive: Summary Performance", fontsize=13)
_save("08_summary_metrics.png")

print(f"\nFigures written to {FIG_DIR}/")
