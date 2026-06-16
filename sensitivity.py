"""
Sensitivity Analysis
====================

Sweeps five parameters to map *when* adaptive dispatching helps most:
  1. total demand level        (0.6x - 1.6x baseline)
  2. peak demand strength       (peak multiplier 1.5 - 3.5)
  3. demand randomness          (noise std 0.0 - 0.3)
  4. bus capacity               (30 - 70 passengers)
  5. adaptive queue thresholds  (T1/T2 pairs)

Packaged from the original notebook (CEE_4800_Project.ipynb); the
self-contained simulation function is unchanged. Figures are written to
./figures and summary tables are printed.

Run:
    python sensitivity.py

CEE 4800: Engineering Smart Cities, Cornell University (Spring 2026)
Authors: Catherine Orders and Nawal O'Neil
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG_DIR = "figures"
os.makedirs(FIG_DIR, exist_ok=True)

# Shared constants (match simulation.py)
total_time = 300
n_stops = 5
travel_time = 10
fixed_headway = 10
h_min, h0, h_max = 5, 10, 15
base_rates = np.array([1.2, 1.0, 0.8, 0.9, 0.7])


def _save(name):
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, name), dpi=150, bbox_inches="tight")
    plt.close()


def run_simulation_sensitivity(demand_scale=1.0, peak_multiplier=2.5,
                               noise_std_value=0.1, threshold1=25, threshold2=50,
                               capacity=50, schedule_type="fixed", seed_value=1):
    """Self-contained run used for parameter sweeps. Returns summary metrics."""
    np.random.seed(seed_value)

    def multiplier(t):
        if 60 <= t < 150:
            return peak_multiplier
        elif 150 <= t < 240:
            return 1.5
        else:
            return 1.0

    # Generate demand for this parameter set
    arrivals_all = []
    for t in range(total_time):
        g_t = multiplier(t)
        row = []
        for alpha_i in base_rates:
            epsilon = np.random.normal(0, noise_std_value)
            lambda_i = max(alpha_i * demand_scale * g_t * (1 + epsilon), 0)
            row.append(np.random.poisson(lambda_i))
        arrivals_all.append(row)
    arrivals_all = np.array(arrivals_all)
    total_arrivals = arrivals_all.sum()

    queues = [[] for _ in range(n_stops)]
    buses = []
    total_wait_time = 0
    total_boarded = 0
    total_left_behind = 0
    total_queue_history = []
    avg_occupancy_history = []
    next_dispatch_time = 0

    for t in range(total_time):
        for stop in range(n_stops):
            for _ in range(arrivals_all[t, stop]):
                queues[stop].append(t)

        total_queue_now = sum(len(q) for q in queues)

        dispatch_bus = False
        if schedule_type == "fixed":
            if t % fixed_headway == 0:
                dispatch_bus = True
        elif schedule_type == "adaptive":
            if t >= next_dispatch_time:
                dispatch_bus = True
                if total_queue_now < threshold1:
                    chosen_headway = h_max
                elif total_queue_now < threshold2:
                    chosen_headway = h0
                else:
                    chosen_headway = h_min
                next_dispatch_time = t + chosen_headway

        if dispatch_bus:
            buses.append({"current_stop": 0, "next_arrival_time": t,
                          "completed": False, "onboard": 0})

        for bus in buses:
            if bus["completed"] or t != bus["next_arrival_time"]:
                continue
            stop = bus["current_stop"]
            available_space = capacity - bus["onboard"]
            n_waiting = len(queues[stop])
            n_board = min(available_space, n_waiting)
            for _ in range(n_board):
                arrival_time = queues[stop].pop(0)
                total_wait_time += t - arrival_time
            bus["onboard"] += n_board
            total_boarded += n_board
            total_left_behind += max(n_waiting - n_board, 0)
            if stop == n_stops - 1:
                bus["onboard"] = 0
                bus["completed"] = True
            else:
                bus["current_stop"] += 1
                bus["next_arrival_time"] = t + travel_time

        buses = [bus for bus in buses if not bus["completed"]]
        total_queue_history.append(sum(len(q) for q in queues))
        occ = [bus["onboard"] / capacity for bus in buses]
        avg_occupancy_history.append(np.mean(occ) if occ else 0)

    return {
        "avg_wait_time": total_wait_time / total_boarded if total_boarded else 0,
        "max_queue": max(total_queue_history),
        "service_level": total_boarded / total_arrivals if total_arrivals else 0,
        "total_left_behind": total_left_behind,
        "avg_occupancy": float(np.mean(avg_occupancy_history)),
        "total_boarded": total_boarded,
    }


def compare_schedules(**kwargs):
    f = run_simulation_sensitivity(schedule_type="fixed", **kwargs)
    a = run_simulation_sensitivity(schedule_type="adaptive", **kwargs)
    return {
        "fixed_wait": f["avg_wait_time"], "adaptive_wait": a["avg_wait_time"],
        "fixed_queue": f["max_queue"], "adaptive_queue": a["max_queue"],
        "fixed_service": f["service_level"], "adaptive_service": a["service_level"],
    }


# --- 1. Demand level ---
demand_levels = [0.6, 0.8, 1.0, 1.2, 1.4, 1.6]
demand_df = pd.DataFrame([{**compare_schedules(demand_scale=d), "demand_level": d}
                          for d in demand_levels])

plt.figure(figsize=(8, 4))
plt.plot(demand_df["demand_level"], demand_df["fixed_wait"], marker="o", label="Fixed")
plt.plot(demand_df["demand_level"], demand_df["adaptive_wait"], marker="o", label="Adaptive")
plt.xlabel("Demand Multiplier"); plt.ylabel("Average Wait Time (min)")
plt.title("Sensitivity: Wait Time vs Demand Level"); plt.legend(); plt.grid(True)
_save("09_sensitivity_demand_wait.png")

plt.figure(figsize=(8, 4))
plt.plot(demand_df["demand_level"], demand_df["fixed_service"], marker="o", label="Fixed")
plt.plot(demand_df["demand_level"], demand_df["adaptive_service"], marker="o", label="Adaptive")
plt.xlabel("Demand Multiplier"); plt.ylabel("Service Level"); plt.ylim(0, 1.05)
plt.title("Sensitivity: Service Level vs Demand Level"); plt.legend(); plt.grid(True)
_save("10_sensitivity_demand_service.png")

# --- 2. Peak strength ---
peak_levels = [1.5, 2.0, 2.5, 3.0, 3.5]
peak_df = pd.DataFrame([{**compare_schedules(peak_multiplier=p), "peak": p}
                        for p in peak_levels])

plt.figure(figsize=(8, 4))
plt.plot(peak_df["peak"], peak_df["fixed_wait"], marker="o", label="Fixed")
plt.plot(peak_df["peak"], peak_df["adaptive_wait"], marker="o", label="Adaptive")
plt.xlabel("Peak Demand Multiplier"); plt.ylabel("Average Wait Time (min)")
plt.title("Sensitivity: Wait Time vs Peak Demand Strength"); plt.legend(); plt.grid(True)
_save("11_sensitivity_peak_wait.png")

# --- 3. Bus capacity ---
cap_levels = [30, 40, 50, 60, 70]
cap_df = pd.DataFrame([{**compare_schedules(capacity=c), "capacity": c}
                       for c in cap_levels])

plt.figure(figsize=(8, 4))
plt.plot(cap_df["capacity"], cap_df["fixed_queue"], marker="o", label="Fixed")
plt.plot(cap_df["capacity"], cap_df["adaptive_queue"], marker="o", label="Adaptive")
plt.xlabel("Bus Capacity"); plt.ylabel("Maximum Queue Length")
plt.title("Sensitivity: Maximum Queue vs Bus Capacity"); plt.legend(); plt.grid(True)
_save("12_sensitivity_capacity_queue.png")

# --- 4. Adaptive thresholds ---
threshold_cases = [(15, 30), (25, 50), (35, 70), (50, 100)]
threshold_df = pd.DataFrame([
    {"T1": t1, "T2": t2,
     **{k: run_simulation_sensitivity(threshold1=t1, threshold2=t2, schedule_type="adaptive")[k]
        for k in ["avg_wait_time", "max_queue", "service_level"]}}
    for t1, t2 in threshold_cases
])

labels = [f"T1={r.T1},T2={r.T2}" for r in threshold_df.itertuples()]
plt.figure(figsize=(9, 4))
plt.bar(labels, threshold_df["avg_wait_time"])
plt.xlabel("Threshold Case"); plt.ylabel("Average Wait Time (min)")
plt.title("Sensitivity: Adaptive Wait Time vs Thresholds")
plt.xticks(rotation=20); plt.grid(axis="y")
_save("13_sensitivity_thresholds.png")

print("Demand-level sweep:")
print(demand_df.round(3).to_string(index=False))
print("\nPeak-strength sweep:")
print(peak_df.round(3).to_string(index=False))
print("\nThreshold sweep:")
print(threshold_df.round(3).to_string(index=False))
print(f"\nSensitivity figures written to {FIG_DIR}/")
